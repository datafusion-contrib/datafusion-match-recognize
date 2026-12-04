# Test file Format and Layout Reference

This reference defines the repository conventions enforced or consumed by the
shared test file parsers and end-to-end runners. SQLLogicTest syntax outside
these repository extensions follows the upstream `sqllogictest` format.

## File kinds

| Suffix | Contract |
| --- | --- |
| `.slt` | Discoverable SQLLogicTest test file containing statements and query expectations. |
| `.slt.part` | Include-only SQLLogicTest fragment; not discovered as a standalone test. |
| `.srt` | SQL text followed by `----` and the expected parsed source snapshot. |

Updating an `.srt` test file preserves its SQL and refreshes the expected output
or error.

SQLLogicTest test files may mix commands and `include` directives. The native
parser expands includes in place, relative to the containing file, so included
setup runs before the commands that follow it.

Source-snapshot (`.srt`) wrappers use a stricter include-only resolver
(`resolve_test_includes`). These wrappers may contain only comments, blank
lines, and `include` directives; that resolver rejects mixed command/include
files and include cycles. Benchmark `.slt` wrappers use the native
`sqllogictest::parse_file` parser described above.

## Directory semantics

`execution/`, `source_snapshots/`, and `explain/` are DataFusion-owned suites.
The first path component below `execution/` identifies the dataset: `synthetic`,
`tpch`, or `tpcds`. `explain/` currently covers `synthetic` and `tpch` (TPC-DS
plan checks live under `compatibility/explain/tpcds/`).

`compatibility/` contains the cross-engine compatibility, plan-compilation, and
comparison benchmark suites (`execution/`, `explain/`, and `benchmarks/`).

Top-level `benchmarks/` contains the multi-engine benchmark suites:
- `benchmarks/core/` (`C01`–`C48`) for Suite A cross-engine Core workloads
- `benchmarks/diagnostics/` (`D01`–`D21`) for Suite B optimization diagnostics
- `benchmarks/tpcds/queries/` (`Q01`–`Q16`) for scalable TPC-DS companion queries
The discoverable wrappers are the sibling Core, Diagnostic, and TPC-DS `.slt`
shards.

`shared/setup/` contains reviewed setup SQL. `shared/data/` and
`shared/trino-artifacts/` contain generated or downloaded local artifacts and
remain untracked. `scratch/` is excluded from corpus validation and is not part
of the default test scope.

Synthetic and source-snapshot suites do not require generated TPC tables.
TPC-H and TPC-DS suite paths select their respective generated datasets at
scale factors 0.01 and 1.
Compatibility and benchmark paths retain their dataset defaults. When a
compatibility file's SQL and included setup are self-contained, put the
declaration below in the file header before any include, command, condition,
or `CASE_ID`.

```text
# TPC_DATASET: none
```

The override also applies to derived queries: verify the owner's input and all
included setup before using it. It avoids TPC generation/registration. Trino
creates a private memory schema for each self-contained file, shares it across
that file's connections, and drops it after execution or completion, including
failures; DuckDB resets its in-memory session per file. Local table names can
therefore be reused by concurrent files. TPC
files retain their shared populated schemas. This is a file setup requirement,
not a coverage dimension or a per-command condition.

## Unified test layout

Static and stateful `DEFINE` test cases live together under the same suite
and dataset directories (`execution/`, `explain/`, `source_snapshots/`,
`compatibility/`, and `benchmarks/`). TPC-DS remains opt-in.

## Case identity

Repository semantic cases begin with:

```text
# CASE_ID: <stable-id>
```

`CASE_ID` values are globally unique across `.slt`, `.slt.part`, and `.srt`
files. Every authored `MATCH_RECOGNIZE` command must belong to a case. One case
may contain at most one semantic command. Setup statements can precede the
first case or live in shared includes.

Query-ownership and dimension records belong in the case header, after
`CASE_ID` and before its first command.

## Optional coverage dimensions

A case may have one dimensions record:

```text
# DIMENSIONS: feature=define,navigation; evaluator=incremental; backend=registers; dataset=synthetic; risk=null-boundary
```

| Key | Required when record exists | Values |
| --- | --- | --- |
| `feature` | Yes | One or more comma-separated lower-kebab-case tags |
| `dataset` | Yes | Exactly one of `synthetic`, `tpch`, or `tpcds` |
| `evaluator` | No | Any non-duplicated subset of `static`, `incremental`, `hybrid`, `deferred` |
| `backend` | No | Any non-duplicated subset of `registers`, `accumulator` |
| `risk` | No | Comma-separated lower-kebab-case tags |

Keys are separated with semicolons. Duplicate keys or values are invalid.
Tags are optional across the corpus. Use them only for behavior that needs a
machine-readable inventory. `match-recognize-test-utils` corpus tests validate
the records and coverage dimensions.

## SQL ownership and derivation

The ownership directives are:

| Directive | Meaning |
| --- | --- |
| `QUERY_FROM_CASE: <id>` | This case obtains its SQL from the named owner. |
| `QUERY_FROM_FILE: <path>` | Selects the owner's file relative to `test_files/`. Valid only with `QUERY_FROM_CASE`. |
| `QUERY_LOCAL: <reason>` | Marks an intentionally independent explain query; the reason must be nonempty. |

`QUERY_FROM_CASE` and `QUERY_LOCAL` are mutually exclusive. Owners cannot be
derived, so chains and cycles are invalid. Referenced paths must resolve below
`test_files/`.

Derivation is supported only in `.slt` files below `execution/`, `explain/`,
`compatibility/execution/`, or `compatibility/explain/`:

- An execution-derived case must provide `QUERY_FROM_FILE`.
- A DataFusion explain case defaults to the same relative path below
  `execution/`. An explicit owner may be below that execution root or the same
  dataset's explain root. An explain-local owner must carry `QUERY_LOCAL`.
- A compatibility explain case follows the same rule for the compatibility
  execution and explain roots. It may also refer to any benchmark query part
  below `benchmarks/`.

Within each DataFusion dataset's execution or explain root, and within each
compatibility execution or explain root, an authored `MATCH_RECOGNIZE` SQL
string has one owner. TPC-H benchmark query parts share the compatibility
execution ownership domain. A repeated query uses the ownership directives
instead of another authored copy.

### Placeholders and explain modes

A derived explain command contains exactly:

```sql
EXPLAIN /* DERIVED_QUERY */ SELECT 1;
```

A derived execution command contains exactly:

```sql
/* DERIVED_QUERY */ SELECT 1;
```

The runner replaces only that body in memory, including when a wrapper
includes the derived test file. For golden completion, select the file with the
derived query directly so completion can restore its placeholder before writing
the test file.
Both placeholders require a case with `QUERY_FROM_CASE`. Test file execution
and corpus validation reject orphaned placeholders.

For explain cases, a `query TT` header requests snapshot mode and materializes
`EXPLAIN <owner SQL>`. A `statement ok` header requests compile-only mode and
materializes a terminated `EXPLAIN` statement. Other command shapes are
invalid for explain derivation.

Keep compile-only mirrors for a distinct formatting or planning contract.
Representative Trino formatting cases complement the DataFusion plan snapshots;
ordinary result owners already exercise planning. Do not add a compile-only
mirror for every result case or another execution alias with the same engine,
configuration and expected rows as its benchmark owner.

## Conditions and discovery

Place a one-shot `skipif <engine>` immediately before the command it controls.
The test file parser associates it with that command only.

Root-scoped filters such as `execution/tpcds`, `explain/tpch`, or
`compatibility/execution` match from `test_files/`. TPC-DS compatibility
test files remain opt-in: a broad compatibility filter does not select a path
containing a `tpcds` component unless the filter names `tpcds`.
Use `cargo sqltest tpcds` for the scale-factor-1 TPC-DS execution and plan scope.
Without explicit path filters, `--trino` and `--duckdb` default to both
`benchmarks/` and the non-TPC-DS `compatibility/` suites
(`COMPATIBILITY_DEFAULT_FILTER_PREFIXES`); explicit path filters such as
`compatibility` or `benchmarks` narrow selection to that prefix.

In Substrait mode, synthetic execution test files are the default. Select TPC-H
explicitly. Matcher source references use positions and survive alias loss.
Cases that depend on unsupported structured source expressions (such as `LIKE`,
`ILIKE`, or `IS DISTINCT FROM` over pattern or navigation references) or
upstream Substrait codec limitations (such as `generate_series`,
`DurationNanosecond` default literals, or timestamp timezone metadata loss)
carry an explicit `skipif substrait` condition with the specific reason.

## Numeric comparison

DataFusion, Substrait, Trino, and DuckDB checks retain the rendered precision of
numeric results. Decimal values are normalized without converting them through a
floating-point value. DataFusion and DuckDB floats use SQL test output
precision; Trino retains the numeric text returned by the server.
Text and integer columns are compared exactly after the existing path and
interval normalization; numeric-looking text remains text.
Column separators may contain extra spaces for alignment. Spaces within Text
values, including leading spaces and trailing spaces before another column,
are retained; alignment padding cannot replace required Text spaces or empty
column separators. Additional whitespace at a Text boundary is indistinguishable
from alignment padding. To check significant boundary spaces, wrap the value
in visible delimiters, such as `CONCAT('[', value, ']')`, or assert its length.

DataFusion-owned suites under `execution/` require exact numeric equality by
default, including under `--substrait` and `--complete`. Exact numeric
comparison accepts mathematically equivalent forms such as `10` and `10.00`
(and `1200.2` and `1200.200000`), matches NaN with NaN, requires infinities to
have the same sign, and applies no rounding or roundoff allowance.

Cross-engine suites under `compatibility/` and `benchmarks/` use authored-scale
tolerance by default. A numeric expectation allows half a unit in its last
decimal place (`5 * 10^-(scale + 1)`), with `scale = max(expected_scale, 2)` so
tolerance never exceeds `0.005` even for integer-looking expectations such as
`0`. For example, `2000.654321` matches an expectation of `2000.65`, while
`2000.65` does not match `2000.654321`, and `0.006` does not match `0`. This
absolute authored-scale tolerance applies to both floating-point and `DECIMAL`
columns in cross-engine suites because SQL engines legitimately return
different result types or decimal scales for operations such as `AVG(DECIMAL)`
(for example, Trino preserves input scale, DataFusion widens scale by four
digits, and DuckDB returns `DOUBLE`), and Trino's TPC-H connector exposes
price and discount columns as `DOUBLE` while DataFusion and DuckDB read them
as `DECIMAL`. Native Trino and DuckDB `DOUBLE` and `REAL`/`FLOAT` columns
additionally allow one unit in the last binary place for arithmetic roundoff
at a rounding boundary.

If a SQL test sort mode loses column identity, the check requires exact
normalized output instead of applying numeric tolerance.

Use `--exact-numerics` to require exact numeric equality in suites that
otherwise apply authored-scale tolerance (such as `compatibility/` or
`benchmarks/`):

```bash
cargo sqltest --exact-numerics benchmarks
```

Review precision changes one test file at a time using the
[test file authoring workflow](adding_a_test.md#check-the-narrow-path).

## Benchmark query parts

Built-in benchmark queries are include-only parts below `benchmarks/`:

| Dataset & Suite | Filenames | Stable case IDs |
| --- | --- | --- |
| TPC-H Core (`--suite core`) | `core/c01*.slt.part` through `c48*.slt.part` | `BM-CORE-C01` through `BM-CORE-C48` |
| TPC-H Diagnostic (`--suite diagnostic`) | `diagnostics/d01*.slt.part` through `d21*.slt.part` | `BM-DIAG-D01` through `BM-DIAG-D21` |
| TPC-DS (`--dataset tpcds`) | `tpcds/queries/q01*.slt.part` through `q16*.slt.part` | `BM-TPCDS-Q01` through `BM-TPCDS-Q16` |

Each part declares structured metadata (`# BENCHMARK_SUITE:`, `# BENCHMARK_GROUP:`,
`# BENCHMARK_TIER:`, and for diagnostics `# DIAGNOSTIC_TARGET:` and
`# DIAGNOSTIC_CONTROL:`, plus optional `# BENCHMARK_PRESORT:`). Each part
contains one case and is included by exactly one discoverable parent shard.
Preserve native result types and deterministic `ORDER BY` whenever row order
is observable. DataFusion-only queries place one-shot `skipif trino` and
`skipif duckdb` directives immediately before each command.

See the [`cargo mt` CLI reference](../../match-recognize-devtools/src/cli/README.md)
(including `cargo mtd bench --list`) and
[`benchmarks/README.md`](benchmarks/README.md) for `bench` suites, selectors,
and tiers.

Numbered CLI selections, including ranges, lists, and the default selection,
preserve each benchmark's ordered `statement ok` setup and cleanup around its
selected workload query. These statements run outside timed iterations.
Conditions apply to one command at a time: repeat `skipif trino` and
`skipif duckdb` before every DataFusion-only setup, query, and cleanup command.

Benchmark resolution removes a trailing output `LIMIT`. Any bound required for
the measured input must therefore be inside the query rather than supplied only
by that final limit. Dataset-specific input policy, workload group summaries,
and suite notes live in [`benchmarks/README.md`](benchmarks/README.md).

## Implementation references

- [`test_cases.rs`](../../match-recognize-test-utils/src/engines/test_cases.rs)
  parses case headers, commands, includes, and query blocks.
- [`test_cases/derivation.rs`](../../match-recognize-test-utils/src/engines/test_cases/derivation.rs)
  defines ownership domains, placeholders, and materialization.
- [`test_cases/dimensions.rs`](../../match-recognize-test-utils/src/engines/test_cases/dimensions.rs)
  defines coverage fields and values.
- [`tests/sqltests.rs`](../tests/sqltests.rs) selects suites and generated data.
