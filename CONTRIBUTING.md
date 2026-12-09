# Contributing to DataFusion MATCH_RECOGNIZE

The [code map](docs/query_lifecycle.md#find-the-code) helps you find the relevant
crate or module. Its README explains the local code and tests.

## Development requirements

Use Rust through rustup and run commands from the workspace root. The checked-in
[`rust-toolchain.toml`](rust-toolchain.toml) selects the toolchain, `rustfmt`, and
Clippy. Contributor commands also need Python 3 and the Protocol Buffers compiler
(`protoc`); the contributor tool includes Substrait support.

Java is needed for the optional Trino engine. Its required major version is
documented in [`match-recognize-test-utils/src/trino_support/README.md`](match-recognize-test-utils/src/trino_support/README.md#local-lifecycle)
and enforced by [`match-recognize-test-utils/src/trino_support/trino.rs`](match-recognize-test-utils/src/trino_support/trino.rs).

Use `cargo sqltest` for SQL logic tests and golden expectations, `cargo test`
for crate and integration tests, and `cargo mt` (or debug `cargo mtd`) for
`bench`, `explain`, `fuzz`, and `run`.

## Make a change

Start with the query, API call, or developer command whose behavior matters.
Follow it to the owning crate or module and read the local README, relevant
callers, and existing tests. Keep each pull request focused on one fix, feature,
or related set of changes. Check `git status --short` before editing so you can
preserve other work in the checkout.

- Exercise the change through an entry point its callers use. For SQL results,
  use inputs where the expected and faulty behaviors produce different rows.
  Use EXPLAIN or a route test for a plan choice, and a controlled Rust test for
  state lifetimes. The [SQL test reference](match-recognize-testing-e2e/test_files/README.md)
  describes the test file layout.
- Format Rust with `rustfmt` and keep Clippy free of warnings.
- Update affected documentation and public API Rustdoc. Explain subtle
  correctness requirements beside the code.

## Validate the change

Start with the smallest unit test, integration target, or `cargo sqltest`
filter that exercises the change. For example, this checks pattern syntax and
shared pattern types:

```bash
cargo test -p datafusion-match-recognize --lib core::
```

| Change | Check |
| --- | --- |
| Markdown links | `lychee '**/*.md'` |
| Workspace compilation | `python3 ci/scripts/modules/tracked_file_policy.py && cargo check --workspace --all-targets` |
| Broader checks | `./ci/scripts/modules/rust_lint.sh`, `./ci/scripts/modules/rust_clippy.sh`, `./ci/scripts/modules/rust_docs.sh`, `cargo test --workspace --all-targets --all-features`, `cargo test --workspace --doc --all-features`, and `cargo sqltest --substrait execution/synthetic` |

Broaden validation when a failure or an affected dependency points to an
interaction the focused test misses. Changes spanning several components or the
build and test tooling can warrant the full local CI script set and workspace
tests. For prose-only edits, review the diff and run the docs lint.
Releases have their own [validation requirements](docs/workflows/publication_checklist.md).

Update saved test results only through `cargo sqltest --complete <path>`,
using one file or the narrowest affected directory. Review the full generated
diff, including shared include files, then recheck the same scope with
`cargo sqltest <path>`. Static and stateful SQL cases share one unified test
layout (see the [SQL test reference](match-recognize-testing-e2e/test_files/README.md),
[adding a test](match-recognize-testing-e2e/test_files/adding_a_test.md), and the
[CLI reference](match-recognize-devtools/src/cli/README.md)).

## Design defaults

Prefer typed enums and structs to string identifiers. Prefer modules within an
existing crate; explain what a new crate makes easier to use, maintain, or build.

Usually remove replaced code in the same change. When a staged migration is
safer, explain why the temporary code is needed and how it will be removed.

## Review changes

Aim for practical reliability and simplicity. Defensive checks, wrappers, tests,
and documentation all have maintenance costs. A review can finish without finding
anything to change.

Treat wording in a name, comment, or document as a standalone finding only if
you can identify a concrete mistake a user or maintainer could reasonably make
by relying on it. A documented test command that silently skips the advertised
cases qualifies. If wording is the only concern and you cannot identify such a
mistake, leave the edit for related work.

Trace a suspected defect from a realistic query, integration, or tool invocation
to the code that owns it. For delegated behavior, check what DataFusion or the
other dependency does directly. When a dependency defect blocks normal use,
report it upstream and explain the practical need for any local workaround.
Judge helpers by the inputs their callers actually supply, including helpers
that read only checked-in test files.

Prefer a small structural fix proportional to the impact. Check that valid
queries keep their NULL behavior and error semantics. Rejecting a harmless plan
to hide an upstream limitation changes the extension's contract.

Always step back and look at the big picture of the code you are reviewing for
KISS violations and accumulated cruft that can be deleted to shrink project LOC:
dead or single-caller helpers, obsolete fallback or migration paths, unnecessary
staging layers, custom state machines where existing chunk boundaries or cursors
suffice, duplicate logic or abstractions across sibling modules, oversized test
machinery, or over-engineered byte-exact memory accounting where native
DataFusion's standard `MemoryReservation` (`try_grow` / `shrink` / `free`)
granularity keeps the code much simpler. Favor cleanups that achieve a clear net
LOC reduction while checking callers and feature-gated tests that rely on the
behavior, without weakening readability, streaming, SQL error timing,
cooperative yielding, or memory-limit safety.

## Version compatibility

The project follows semantic versioning, using `0.<datafusion-major>.<patch>`
while pre-1.0 (for example, `0.56.x` for DataFusion 56). Project-specific fixes
increment the patch version. Current versions are in [`Cargo.toml`](Cargo.toml).

`datafusion-match-recognize` is the supported public entry point (with
`datafusion-hash-grouped-order` published as a reusable physical operator). Keep
integration code, dependency requirements, installation docs, the crate README,
and Rustdoc consistent when upgrading DataFusion.

## Open a pull request

Run `git diff --check` and audit the diff for scope and tight LOCs before
opening a PR (avoid re-wrapping untouched prose/comments, keep test fixtures
compact, and skip redundant tests already pinned elsewhere). Describe the
problem, the change, and any checks run beyond standard PR CI in plain language
with concise ASCII before/after examples (no Mermaid), avoiding unnecessary
internal jargon. Mention relevant effects on APIs, SQL results, compatibility,
or performance, and anything important left unverified. Link an issue if one
exists.

## License

Do not quote, summarize, link, derive from, or cite private licensed SQL
specification material in public documentation, code comments, pull requests,
or commit messages. Use public standards material, official vendor
documentation, current code, and repository tests instead.

Contributions are licensed under the Apache License, Version 2.0. By submitting
a pull request, you agree that your contribution is licensed on those terms.
