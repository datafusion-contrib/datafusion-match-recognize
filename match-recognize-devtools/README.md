# `match-recognize-devtools`

This private crate implements `matchtool`, the binary behind the workspace's
`cargo mt` and `cargo mtd` aliases. It provides contributor workflows and
diagnostic tools. It is not a downstream library.

The tool supports static and stateful DEFINEs. Engine profiles select
runtime settings. SQL logic tests and golden updates run directly through
`cargo sqltest`.

## Entry Points

| Task | Owner |
| --- | --- |
| Commands, engine selection, and cleanup | [CLI reference](src/cli/README.md); exact options come from `cargo mt --help` |
| Criterion suites and baseline interpretation | [Criterion benchmarks](benches/README.md) |
| Generated-query scope and failure reproduction | [Fuzzer](../match-recognize-test-utils/src/fuzzer/README.md) |
| Performance evidence and measurement choice | [Benchmarking guide](../docs/workflows/benchmarking.md) |

Run aliases from the workspace root. [`.cargo/README.md`](../.cargo/README.md)
defines `cargo mt`, `cargo mtd`, and `cargo sqltest`. `cargo mtd` is the
debug-build form of `matchtool` for work on the tool itself.

## Source Map

| Path | Responsibility |
| --- | --- |
| [`src/cli/`](src/cli/README.md) | Clap arguments, dispatch, engines, query setup, reporting, and cleanup |
| [`benches/`](benches/README.md) | Focused Criterion targets |

The crate enables `datafusion-match-recognize`'s workspace-only `internal-bench`
feature for Criterion construction helpers and read-only observations. Those
hooks are not production routing controls or part of the application API.
