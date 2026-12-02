# `cargo mt` Command Reference

`cargo mt` runs the repository-private `matchtool` binary in release mode from
the workspace root. Use release mode for `fuzz`, `bench`, and heavy `run`
workloads. The debug wrapper `cargo mtd` runs the same binary in debug mode for
fast iteration on the tool itself and metadata commands such as `bench --list`.

The binary supports static and stateful DEFINEs. Fuzzing accepts
`--define-generation static|match-aware` to select its SQL grammar. The default
is `match-aware`.

`matchtool` provides four focused commands: `bench` (`b`), `explain` (`x`),
`fuzz` (`f`), and `run` (`r`). Clap-generated help lists the exact options,
defaults, accepted values, and aliases:

```bash
cargo mt --help
cargo mt <command> --help
```

## Query commands

### Query selection and setup

- **Selectors and cleanup**: `bench`, `explain`, `fuzz`, and `run` accept
  repeatable engine-profile selectors (`-e` / `--engine`) and resolve query
  inputs before acquiring engines or data. Shared query labels are
  disambiguated with numbers (and source path when available, including after
  table truncation). Commands clean up after initialization, execution, or
  output failures (retaining both causes if work and cleanup both fail; schema
  cleanup is best-effort).
- **Memory pool**: DataFusion and Substrait profiles in one command share a
  **4 GiB memory pool** (including parallel comparisons in `fuzz` and
  `run --compare`). Override with `--memory-limit 8GiB` or
  `--memory-limit unbounded`. The limit covers DataFusion reservations (DuckDB
  and Trino manage their own memory). Under a bounded pool,
  `MatchRecognizeBufferExec` (`memory=headroom-bounded`) caps the combined
  aggregate buffer across all merge partitions at `min(256 MiB, 12.5% of pool)`,
  bypasses buffering when the per-partition share of that aggregate budget is
  below 64 KiB (i.e. pools below 512 KiB/partition), and pauses speculative
  lookahead at 75% pool usage; required allocations still fail on exhaustion.
- **Trino timeouts**: A Trino timeout stops later queries (and aborts active
  `run --compare` or `fuzz` comparisons), requests cancellation via `nextUri`,
  and retires any locally managed JVM before exit (even with `--keep-trino`);
  external `TRINO_URI` servers fail closed for operator restart. Completed
  results and the interrupted SQL remain in output; see
  [Trino endpoint ownership](../../../match-recognize-test-utils/src/trino_support/README.md#endpoint-ownership).
- **SQLLogicTest loading**: `bench`, `run`, and `explain` load `.slt` files in
  order. Included and local `statement ok` commands run once per eligible
  engine outside timed iterations (respecting per-command `skipif`/`onlyif`;
  snapshots are not baselines). Numbered benchmarks select their first workload
  query (excluding simple count-only checks); `.slt` paths run all query
  records. In `bench`, a query error records the failure and continues
  remaining engines and queries, saving partial `--output` JSON for engines
  with at least one result.
- **`bench` suites and selectors**: `bench` (`b`) defaults to `--suite core`
  (`C01`–`C48`). Use `--suite diagnostic` (optionally `--auto-control`),
  `--suite all`, `--tier portable|trino-portable|duckdb-portable`,
  `--counterbalanced`, `--presorted`, or named IDs/ranges (`-q C01,C09`,
  `-q D05-D07`). `bench --list` (`-l`) lists every built-in query without
  initializing engines; see the
  [benchmark corpus overview](../../../match-recognize-testing-e2e/test_files/benchmarks/README.md).
- **Plain SQL and Substrait**: Plain SQL and stdin are query-only. Substrait
  runs setup statements directly and routes query plans through
  `match-recognize-test-utils::engines::substrait`.
- **`run --compare`**: Requires at least two engines (first is baseline;
  optional `--fail-fast`), failing on any mismatch, error, timeout, or
  inconclusive result. Queries with fewer than two eligible engines report
  `[SKIP]`; if all selected queries skip without error, the command succeeds.

### Native DuckDB

The optional `duckdb` engine uses upstream DuckDB's native `MATCH_RECOGNIZE`
implementation. Install the pinned preview build in an isolated environment
from the workspace root, then select it alongside DataFusion:

```bash
./ci/scripts/setup_duckdb.sh
cargo mt run -e default -e duckdb -q 1
cargo mt -s 0.1 -p 8 bench -e default -e duckdb -q 1,9 -n 3
cargo mt explain -e duckdb -q 1 --analyze
cargo mt run --compare -e default -e duckdb -q \
  match-recognize-testing-e2e/test_files/compatibility/execution/support/adapter/temporal_adapter.slt
```

- **Environment**: `./ci/scripts/setup_duckdb.sh` installs DuckDB and PyArrow
  under `target/duckdb/venv` (`DUCKDB_PYTHON` overrides the Python executable);
  pass `--test` to run the live worker regression suite. Keeping DuckDB behind
  a Python worker avoids a local C++ build in the Rust binary.
- **Execution model**: One persistent in-memory DuckDB connection per profile
  keeps setup statements and temporary tables across queries, registers the
  cached Parquet data used by DataFusion, and applies `-p` as DuckDB's thread
  count. Matching and expression evaluation run in native DuckDB; unsupported
  preview SQL is reported unchanged.
- **Commands and limits**: Available in `run`, `bench`, `explain`, and `fuzz`
  with text `EXPLAIN` and `EXPLAIN ANALYZE` (DataFusion PGJSON and native
  metric filters do not apply). Query deadlines interrupt execution and
  terminate unresponsive workers.
- **Timing and results**: Benchmark timing covers native planning, execution,
  and Arrow batch draining inside the worker (excluding Python startup, table
  registration, and JSON transport; Python submission and batch iteration stay
  inside). Full results cross the process boundary as Arrow IPC and reuse
  DataFusion's formatting and comparison types; see the
  [benchmarking guide](../../../docs/workflows/benchmarking.md).

### Explain formats and metrics

`explain` defaults to text plans for all engines. `--format pgjson` saves
DataFusion's native physical-plan JSON, suitable for PostgreSQL plan viewers.
Text output for `-e substrait` also includes the exact serialized Substrait
input as JSON before the imported logical plan and physical plan. The input
remains in the diagnostic if a later import or execution step fails.
Select exactly one query and one DataFusion or
Substrait engine, and use `--output` for a parseable JSON file; stdout also
contains command progress:

```bash
cargo mt explain -q 1 --format pgjson -o plan.json
cargo mt explain -q 1 -a --analyze-level summary --analyze-categories rows
```

`--analyze-level summary|dev` and `--analyze-categories` require `--analyze`.
Categories accept `all`, `none`, or a comma-separated selection of `rows`,
`bytes`, `timing`, and `uncategorized`. These options filter the native renderer;
they do not change execution. Trino and DuckDB support text output without these
native metric options. Invalid
engine/format combinations fail before setup. A PGJSON timeout fails the command;
DataFusion text analysis can retain partial metrics.

### Result preview limits and output files

`run` preserves result ordering and existing row limits and offsets. It caps
simple queries at the SQL root. Complex `LIMIT` and `FETCH` clauses, and Trino
queries with `OFFSET` at any depth, retain their SQL and may collect the full
result before trimming the preview to `--max-rows`.

`fuzz --generate-only <dir>` writes generated SQL and a provenance manifest
without acquiring engines or data.

`run`, `explain`, and `bench` reject output paths that would overwrite a
selected SQL or SQLLogicTest input, including wrapper files and nested includes.

`bench -o results.json` writes one flat `BenchmarkResults` JSON file per engine
(containing `benchmark_name`, `queries`, and `metadata`), appending the engine
label and normalized profile to the path. The default engine produces
`results_datafusion_default.json`. Profile filename components escape
punctuation and uppercase letters as `~hh` bytes. Long filenames use a SHA-256
suffix and keep the output stem when it fits. JSON `benchmark_name` retains the
full profile identity, and `metadata.profile_selector` records the canonical
profile selector. Custom `@label` display labels appear in the output filename,
table output, the in-memory `BenchRunResults` map, and
`metadata.profile_selector`.

Benchmark JSON also records `metadata.invocation`: dataset and scale, resolved
partitions, requested batch size, timeout, iteration count, command, executable
SHA-256 and the runtime checkout's revision and dirty state. Paths and arguments
that cannot be represented as UTF-8 appear as escaped diagnostic strings.
Terminal-only benchmarks skip collecting this metadata. Each query retains its
resolved `query_sql` and successful `iteration_times`.

### Result comparison

`run --compare` compares columns by position because engines assign
different names to unaliased expressions. Fuzzing also checks column names.
Numeric comparisons allow an absolute or relative difference of `1e-12` when
either engine returns a floating-point value. Integer and decimal results are
compared exactly when neither side is floating-point. A decimal compared with
a float also allows a difference smaller than one unit of its declared scale,
because decimal aggregates can truncate fractional digits. Text and NULL remain
distinct from numbers. Arrow dictionary columns are compared using their value
types. Timing totals and comparisons include only successful queries, not
timeouts or errors.

## Source map

- `mod.rs` defines global arguments, Clap subcommands, and dispatch.
- `bench.rs`, `explain.rs`, `fuzz.rs`, and `run.rs` own their corresponding
  commands.
- `engines/engine_spec.rs` and `engines/` define engine-profile resolution and
  adapters. SQL and Substrait share result execution after their distinct
  planning steps.
- `comparison.rs` and `results.rs` define cross-engine outcomes and command
  result records.
- `setup.rs` and `shared/` (including `shared/queries.rs`) provide shared data,
  query discovery and selectors, endpoint, output, and cleanup setup.
