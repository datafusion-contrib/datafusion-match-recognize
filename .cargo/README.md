# Workspace Cargo Configuration

[`config.toml`](config.toml) defines three workspace-wide aliases. Run them from
the workspace root.

| Alias | Expansion | Contract |
| --- | --- | --- |
| `cargo mt` | `cargo run --release -p match-recognize-devtools --bin matchtool --` | Release `matchtool` for `bench`, `explain`, `fuzz`, and `run` |
| `cargo mtd` | `cargo run -p match-recognize-devtools --bin matchtool --` | Debug `matchtool` for tool iteration and metadata (`bench --list`) |
| `cargo sqltest` | `cargo test -p match-recognize-testing-e2e --test sqltests --` | SQL logic tests, golden updates (`--complete`), Trino (`--trino`), DuckDB (`--duckdb`), and Substrait (`--substrait`) |

Arguments after `cargo mt` or `cargo mtd` are passed to `matchtool`. Its exact
command surface comes from `cargo mt --help`. The [`cargo mt`
reference](../match-recognize-devtools/src/cli/README.md) provides the
maintained overview, and the [SQL test
reference](../match-recognize-testing-e2e/test_files/README.md) covers
`cargo sqltest`.

Repository aliases must be reproducible across supported machines and useful to
the whole workspace. Package selection keeps unrelated workspace features out of
the CLI build. Personal or machine-specific settings belong in the
developer's user Cargo configuration, not this file. An alias change must
update every repository workflow and documented command that depends on it.
