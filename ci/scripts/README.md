# CI Script Reference

GitHub Actions and local validation runs use the scripts in this directory.
See [CONTRIBUTING.md](../../CONTRIBUTING.md) and the
[`cargo mt` CLI reference](../../match-recognize-devtools/src/cli/README.md)
for the usual local build and test commands. The tables below describe
individual scripts, including their effects and requirements, for running
focused checks or diagnosing CI.

Unless a script documents another context in its own help, invoke it from the
workspace root.

## Top-level scripts

| Path | Behavior and side effects |
| --- | --- |
| [`changed_scope.py`](changed_scope.py) | Selects Rust and MSRV jobs from the event's Git diff; manual runs, force-pushes, and unavailable or empty diffs select every check |
| [`job_summary.py`](job_summary.py) | Writes phase outcomes, selected scope, repository pins and reported test totals to `GITHUB_STEP_SUMMARY`, or stdout locally |
| [`docs_lint.py`](docs_lint.py) | Checks relative Markdown links against files and directories known to Git, rejects absolute local links, allows ignored build paths in backticks, and reports stale DataFusion releases and unmatched fences |
| [`download_trino.sh`](download_trino.sh) | Downloads or reuses the pinned Trino server and connector archives, verifies the versioned checksums, and writes the ignored artifact cache under the shared test files |
| [`setup_duckdb.sh`](setup_duckdb.sh) | Installs the pinned native-MR DuckDB preview and PyArrow in `target/duckdb/venv` for `cargo sqltest --duckdb` and the optional `-e duckdb` CLI engine; `--test` also runs the live worker suite in that environment |
| [`external_quickstart_smoke.sh`](external_quickstart_smoke.sh) | Uses a deterministic app directory under `target/external-adopter-smoke/mr-adopter` and removes it on exit. Tests the four SQL/Substrait adapter configurations and their dependency graphs, and runs the `quickstart` and `running_count` examples with default features |
| [`fuzz_differential.sh`](fuzz_differential.sh) | Runs seeded differential tests with a prebuilt release `matchtool` and retains failures. Choose `pr`, `nightly`, or `nightly-trino`, followed optionally by the SQL grammar (`static` or the default `match-aware`) |
| [`free_disk_space.sh`](free_disk_space.sh) | Checks available runner disk space against a threshold (`CI_MIN_FREE_GB`, default 40 GiB) and removes large preinstalled SDK directories on Ubuntu CI runners only when below threshold; it is destructive and is not a local cleanup command |
| [`hawkeye_fmt.sh`](hawkeye_fmt.sh) | Enforces the pinned HawkEye version and runs the repository source-header check using `ci/license/header.txt` |

## Check modules

| Path | Contract |
| --- | --- |
| [`modules/github_workflow_pins.py`](modules/github_workflow_pins.py) | Checks immutable Action refs in workflows and local composite actions, pinned Ubuntu labels, and explicit least-privilege permission blocks (read-only except job-scoped `id-token: write` on `release.yml`'s `publish` job for crates.io Trusted Publishing); GitHub owns environment protection |
| [`modules/tracked_file_policy.py`](modules/tracked_file_policy.py) | Checks staged blob and tracked worktree sizes against a 1 MiB limit; rejects archives, Parquet and PDF files unless their exact path is allowlisted; reads metadata only |
| [`modules/rust_fmt.sh`](modules/rust_fmt.sh) | Checks workspace Rust formatting |
| [`modules/rust_toml_fmt.sh`](modules/rust_toml_fmt.sh) | Runs `taplo format --check` for repository TOML |
| [`modules/rust_lint.sh`](modules/rust_lint.sh) | Composes `hawkeye_fmt.sh`, `rust_fmt.sh`, and `rust_toml_fmt.sh` for CI and local source checks |
| [`modules/rust_clippy.sh`](modules/rust_clippy.sh) | Runs workspace Clippy for all targets with warnings denied |
| [`modules/rust_docs.sh`](modules/rust_docs.sh) | Builds workspace Rustdoc, including private items, without dependency docs |
| [`modules/rust_coverage.sh`](modules/rust_coverage.sh) | Instruments publishable-package Rust tests once and writes HTML, summary-only JSON, and text reports below `COVERAGE_OUTPUT_DIR` or `target/coverage`; E2E and developer-tool execution is excluded |
| [`modules/rust_msrv.sh`](modules/rust_msrv.sh) | Installs the workspace's declared minimum Rust and compiles `datafusion-match-recognize` with minimal and all-feature configurations |
| [`modules/rust_license_policy.py`](modules/rust_license_policy.py) | Checks workspace license metadata and evaluates dependency SPDX license expressions (`OR`/`/`, `AND`, `WITH`, parentheses) against the allowlist |

See the [workflow ownership map](../README.md#workflow-ownership) for how
ordinary and extended CI invoke these checks.

## Release and inventory modules

| Path | Contract |
| --- | --- |
| [`modules/release_ci_status.py`](modules/release_ci_status.py) | Reads GitHub Actions results and requires successful Code Quality and Build and Test jobs for the exact release commit |
| [`modules/export_tool_versions.sh`](modules/export_tool_versions.sh) | Exports repository tool pins to the `GITHUB_ENV` and `GITHUB_OUTPUT` files supplied by GitHub Actions |
| [`modules/workspace_packages.py`](modules/workspace_packages.py) | Derives workspace inventories and version; checks SemVer for published crates and runs the packaged `quickstart` and `running_count` examples with default features after Cargo's dry run |
| [`modules/rust_package_contents.py`](modules/rust_package_contents.py) | Checks that every publishable package contains `LICENSE`, `NOTICE`, all Rust source files, and registered example sources |

The [Release workflow](../../.github/workflows/release.yml) uses native Cargo
workspace dry-run and publication. Cargo performs package verification,
dependency ordering, and registry waits. The [publication
guide](../../docs/workflows/publication_checklist.md) describes the maintainer
procedure.

Run the focused release-script tests with `python3 ci/scripts/test_release.py`.
Run the documentation-lint regression tests with `python3 ci/scripts/test_docs_lint.py`.
Run all lightweight CI helper tests with:

```bash
python3 -m unittest discover -s ci/scripts -p 'test_*.py'
```

CI uses that same unittest discovery. The optional external engine suites run
locally rather than in hosted CI. For DuckDB:

```bash
./ci/scripts/setup_duckdb.sh --test
cargo sqltest --duckdb compatibility benchmarks
```

For Trino, run `cargo sqltest --trino compatibility benchmarks` or
`env -u TRINO_URI cargo test -p match-recognize-devtools cli::tests -- --ignored --nocapture`.

Workflow validation uses `actionlint .github/workflows/*.yml`. Linux run steps
explicitly select Bash so failures remain failures when output is piped to
`tee`. The destructive runner cleanup and swap setup must not be executed on a
developer host; local workflow checks exercise their command composition only.

See [`modules/tracked_file_policy.py`](modules/tracked_file_policy.py) for size
limits, allowlist exceptions, and symlink rules.
