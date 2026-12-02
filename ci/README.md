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
and `release/**`, and manual dispatches. Its branch/PR concurrency key cancels
superseded runs and avoids duplicate feature-branch push runs.

The fast job checks Python tooling, documentation policy, source headers, and
formatting. Recognized documentation-only paths and non-Rust CI/release tooling
validated by `Code Quality` skip Rust build jobs; crate READMEs, shared Rust
build actions, and unrecognized paths conservatively select them. Rust,
dependency, and build-environment changes also select a minimal/all-feature
`datafusion-match-recognize` MSRV compile check. Manual dispatch selects every
ordinary check.

When Rust checks are in scope, four parallel worker jobs run workspace Rust
tests (`cargo-nextest` + doctests), SQL logic and source snapshot tests
(`sqltests`), Clippy/Rustdoc/docs.rs builds, and standalone adopter smoke
checks (four SQL/Substrait adapter configurations plus examples). A fan-in
`Build and Test` aggregator job verifies all four workers so branch protection
and the release prerequisite gate remain unchanged. Shared Rust setup lives in
[`.github/actions/rust-build-env/action.yml`](../.github/actions/rust-build-env/action.yml),
which uses `sccache` (GitHub Actions Cache v2), `mold`, prebuilt `protoc`, and
a lean Cargo registry archive cache.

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
Formatting tools have a separate versioned binary cache, independent of the
project's Cargo dependency graph.

[`release.yml`](../.github/workflows/release.yml) defines release-candidate and
crates.io publication jobs. Its release gate uses the package, SemVer, license,
and security support in this directory. It first requires successful
Code Quality and Build and Test jobs on the exact release commit. If a
documentation-only change skipped the build, manually dispatch ordinary CI on
the release commit. External comparison engines (Trino and DuckDB) are run
locally by contributors and maintainers rather than in hosted CI. Maintainers
follow the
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
