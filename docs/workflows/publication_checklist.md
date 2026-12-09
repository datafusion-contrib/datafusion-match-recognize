# Publish a Workspace Release

This guide shows maintainers how to validate and publish the workspace crates
through the protected [Release workflow](../../.github/workflows/release.yml).

## Preconditions

GitHub Actions must be able to start jobs. Review branch protection and required
checks when enabling hosted CI for the public repository. Configure the
`crates-io-release` environment with release-ref restrictions and approval rules
supported by the repository's GitHub plan before publishing. Referencing an
environment in YAML does not configure its protections.

Publication authenticates via crates.io Trusted Publishing (OIDC): the `publish`
job requests job-scoped `id-token: write`, exchanges the GitHub OIDC token
through `rust-lang/crates-io-auth-action`, and passes the short-lived registry
token to Cargo as `CARGO_REGISTRY_TOKEN`. Configure Trusted Publishing on every
publishable crate in crates.io for repository
`datafusion-contrib/datafusion-match-recognize`, workflow `release.yml`, and
environment `crates-io-release`. Crates.io only accepts Trusted Publishing
entries for crates that already exist, so introducing a brand-new publishable
workspace crate requires a one-time initial publish with a scoped API token
before registering that crate for Trusted Publishing.

The release commit must already contain:

- one version for every publishable workspace crate;
- a workspace version aligned with DataFusion's major version
  (`0.<datafusion-major>.<patch>` while pre-1.0);
- registry dependencies containing the required upstream fixes, with no
  temporary DataFusion Git pins;
- current dependency constraints, installation examples, crate README, and
  crate Rustdoc; and
- accurate public status and compatibility statements.

Cargo replaces Git-plus-version dependencies with registry dependencies when
packaging. Dependency patch tables do not propagate to host applications.
The packaged extension must resolve its dependencies from crates.io without a
host `[patch.crates-io]` table. Arrow Union support is deliberately excluded
pending [upstream issue #11598](https://github.com/apache/arrow-rs/issues/11598);
it is not a publication prerequisite.

Cargo selects publishable workspace crates, verifies their packages, orders
uploads, and waits for registry availability. Crates marked `publish = false`
are excluded.

## Validate the release commit

Run the local gates from the workspace root:

```bash
python3 ci/scripts/modules/tracked_file_policy.py
lychee '**/*.md'
zizmor .github
cargo deny --locked check advisories licenses
python3 -m unittest discover -s ci/scripts -p 'test_*.py'
./ci/scripts/modules/rust_lint.sh
./ci/scripts/modules/rust_clippy.sh
./ci/scripts/modules/rust_docs.sh
cargo test --workspace --all-targets --all-features
cargo test --workspace --doc --all-features
cargo sqltest --substrait execution/synthetic
./ci/scripts/external_quickstart_smoke.sh
```

Optional cross-engine checks (Trino and DuckDB are not run in hosted CI):

```bash
cargo sqltest --trino compatibility benchmarks
cargo sqltest --duckdb compatibility benchmarks
env -u TRINO_URI cargo test -p match-recognize-devtools cli::tests -- --ignored --nocapture
./ci/scripts/setup_duckdb.sh --test
```

Next, dispatch the GitHub **Release** workflow with the intended
`release_version` and leave `publish` disabled. Two parallel release-candidate
gates validate the commit: `Release Package Gate` verifies successful ordinary
CI for that exact commit (covering tests, Clippy, `docs.rs`, and MSRV) before
checking the requested version, dependency security, license metadata, package
contents, a native workspace publication dry run, and the packaged quickstart
and running-count examples; `Release SemVer Gate` runs SemVer compatibility
checks in parallel. Pending workspace packages are supplied locally and upstream
dependencies resolve from crates.io. This updates only the unpacked package
lockfile, not the repository lockfile.

SemVer comparison is skipped for a crate only when crates.io confirms that it
has no published non-yanked baseline version at or below the current version.
Registry lookup failures fail the gate.

The ordinary CI run must have completed `Code Quality`, `Build and Test`,
`Public API MSRV`, and every ordinary build/test worker job (`Rust Tests
(Core)`, `Rust Tests (Tools)`, `Rust Tests (E2E)`, `SQL Logic and Snapshot
Tests`, `Clippy and Documentation`, `Standalone Adopters (Core)`, and
`Standalone Adopters (Substrait)`) successfully. A documentation-only or
partial-scope run with skipped workers does not qualify; manually dispatch CI
on the exact release commit to execute the full checks. The release gate
rejects missing, pending and failed runs. Do not continue until that commit
passes ordinary CI and both release-candidate gates. Local checks do not
substitute for a workflow that never started or for the configured publication
environment.

## Publish the crates

Publishing invokes `cargo publish` against crates.io and creates public package
versions. Confirm the candidate version and commit before enabling this step.

Use one of the workflow's two publishing triggers:

- dispatch **Release** manually with the matching `release_version` and
  `publish` enabled; or
- publish the GitHub release for the matching tag.

A tag push by itself does not trigger the workflow; use a manual dry-run
dispatch (`publish` disabled) to validate a commit before publishing. Cargo
verifies all selected packages before the first upload. Publication jobs are
serialized across branches and tags.

## Resume a partial publication

Crate publication is not transactional. Cargo stops at the first
failed command, but crates uploaded earlier in the dependency order remain
public. Cargo can also time out while waiting for the registry index after a
successful upload, so the failing command alone does not prove that its crate is
unpublished. A published version cannot be overwritten or deleted. Cargo's
[publishing contract](https://doc.rust-lang.org/cargo/reference/publishing.html)
and [`cargo publish` behavior](https://doc.rust-lang.org/cargo/commands/cargo-publish.html)
describe these constraints.

To resume the same release safely:

1. Compare the workflow log with crates.io and identify every crate whose exact
   version is already public, including the crate named by the failed command.
2. On the release commit, list the publishable packages:

   ```bash
   ci/scripts/modules/workspace_packages.py publishable
   ```

   Identify every unpublished crate. Confirm that the already-published
   packages are available in the registry index.
3. Manually dispatch the **Release** workflow on the same ref. Supply the same
   `release_version`, enable `publish`, and set `publish_packages` to the
   space-separated names of all remaining unpublished crates. Cargo orders
   that selection. Already-published dependencies come from the registry.
4. Verify every package as described below.

Do not include already-published versions: Cargo rejects them. If an uploaded
package is incorrect, stop and make an explicit correction decision instead of
attempting to replace that version.

## Verify the public result

After the workflow succeeds:

1. Confirm every publishable workspace crate has the intended version on
   crates.io.
2. Confirm docs.rs renders `datafusion-match-recognize` and its installation
   contract agrees with the root README and crate README.
3. Run the [application integration
   guide](../integration.md) from a clean
   temporary project using the public crates.io dependency form.
4. Check package metadata, README rendering, license, repository links, and any
   public status badges against their live targets.

If a public target is not live, keep status text explicit rather than implying
that publication succeeded.

## Post-release upstream follow-ups

Once the crates are publicly live, file/link upstream Apache DataFusion
performance issues backed by the published extension and standalone pure-SQL
reproducers (requiring no extension code):

### Small-partition causal `BoundedWindowAggExec` / `WindowAggExec` overhead

`ALL ROWS PER MATCH` running measures lower cleanly to standard SQL window
functions partitioned by `(partition_keys..., __mr_match_number)` ordered by
`__mr_match_sequence_number` over `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`.
Because every match forms a tiny independent window partition (typically 1–10
rows), DataFusion 56.0.0's per-partition `IndexMap` / accumulator initialization
dominates execution time:

- TPC-H SF0.1 `C16` (697k 1-row partitions, running filtered `COUNT`):
  `7.10s` in `BoundedWindowAggExec` vs. `0.52s` in `MatchRecognizePatternExec`.
- TPC-H SF0.1 `C21` (94.5k 2.5-row partitions, running filtered `AVG`):
  `1.15s` in `BoundedWindowAggExec` vs. `0.25s` in `MatchRecognizePatternExec`.

**Standalone pure-DataFusion SQL repro** (no `MATCH_RECOGNIZE` needed):

```sql
-- Reproduce tiny-partition causal window overhead on ~700k 1-row partitions
SELECT
    k,
    grp,
    COUNT(val) FILTER (WHERE flag) OVER (
        PARTITION BY k, grp
        ORDER BY seq
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_cnt
FROM (
    SELECT
        (v / 5)::BIGINT AS k,
        (v % 5)::BIGINT AS grp,
        0::BIGINT AS seq,
        v::BIGINT AS val,
        (v % 3 = 0) AS flag
    FROM generate_series(1, 700000) AS t(v)
);
```

**Action once published:**

1. Link the published `datafusion-match-recognize` crate and the reproducer
   above to upstream DataFusion small-partition / vectorized window tracking
   efforts (e.g., `BoundedWindowAggExec` small-partition fast paths `#27463`,
   vectorized `GroupsAccumulator`-style windows `#15607`, and `Utf8View`
   window-buffer growth `#27516`).
2. Frame our decoupled `StreamingMatchWindowExec`
   (`match-recognize/src/execution/physical/running_window.rs`) explicitly as a
   temporary, zero-coupling workaround we intend to delete as soon as an
   upstream DataFusion release closes the tiny-partition window gap on
   `C14`, `C15`, `C16`, `C21`, and `Q09`.
3. Re-benchmark those five queries without `StreamingMatchWindowExec` on each
   DataFusion major upgrade and retire `running_window.rs` once native
   `BoundedWindowAggExec` / `WindowAggExec` stays within parity.

### `arrow-rs` `GenericByteViewArray::gc()` retains payloads behind NULL or masked views

In Arrow 60.2.0, `GenericByteViewArray::gc()` walks raw view descriptors without
checking the array's `NullBuffer`, so a NULL `Utf8View` or `BinaryView` row
whose descriptor still points into a backing buffer has its unreachable payload
copied into the compacted buffer. Likewise, compacting a nested container
(`Struct`, `FixedSizeList`, `List`, `LargeList`, or `Map`) via child `.gc()`
calls cannot drop out-of-line child payloads hidden behind a NULL parent row
unless the caller propagates ancestor validity masks manually.

- **Local impact:** `running_window::compact_array` (module-private, used for
  lookahead tail batches) delegates to `.gc()`, while
  `halo::copy_single_key_row` (used by `HaloFinalizeExec` for boundary keys)
  and `running_window::compact_scalar` delegate to DataFusion's
  `ScalarValue::compacted()` (which internally calls `.gc()`), so
  manually constructed Arrow inputs that attach a parent or leaf `NullBuffer`
  without zeroing underlying descriptors can retain hidden payload bytes.
  Normal SQL / DataFusion / Parquet execution produces empty (`0u128`) child
  views for NULLs, so we avoid carrying custom recursive validity-mask
  compaction plumbing locally.
- **Action:** File an upstream `arrow-rs` issue/PR so
  `GenericByteViewArray::gc()` skips NULL rows (canonicalizing their views to
  `0u128`), and consider an upstream mask-aware compaction helper if nested
  NULL masking is also needed there.
