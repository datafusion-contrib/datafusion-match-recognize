# Fuzzer Reference

The `cargo mt fuzz` command generates seeded, valid `MATCH_RECOGNIZE` queries
over repository TPC-derived table profiles or small inline precedence inputs.

Use `cargo mt fuzz --help` for the exact command options and defaults.

## Execution modes

With one engine profile, the fuzzer checks completion and result collection.
With multiple profiles, the first is the baseline. Other engines are compared
against its schema, row count, row order, and rendered values. For example:

```bash
cargo mt fuzz -n 100 --engine-profile default --engine-profile trino
```

`substrait` can replace `trino` to compare DataFusion with this package's
Substrait round trip.

The selected dataset, scale factor, timeout, partition count, and batch size
come from the CLI's global options. `--precedence` generates recursive A/B/C
patterns and inline Boolean truth rows: one or two partitions with two to eight
rows each. Nested quantifiers, nullable alternatives, and anchors vary independently.
It returns every match row, including empty matches, without an output limit.
Trino starts matches only at physical input rows; this engine also checks the
position after a partition's final row. Trino comparison patterns must consume
a row when empty matches are visible. Nullable branches inside consuming
patterns remain covered, and normal queries can still use nullable patterns
with `OMIT EMPTY MATCHES`. DataFusion-only profiles retain visible empty matches,
with and without end anchors.

## Generation profiles

| Profile | Bias |
| --- | --- |
| `balanced` | Broad default search space |
| `deferred-heavy` | Aggregate- and navigation-heavy `DEFINE` predicates |
| `empty-heavy` | Empty-capable patterns and empty-match row modes |
| `skip-heavy` | Non-default restart strategies |
| `exclusion-heavy` | Exclusion patterns |
| `optimizer-heavy` | Alternation, grouping, `PERMUTE`, and repetition |
| `boundary-heavy` | Inputs crossing common batch boundaries |
| `path-history-heavy` | Deferred history reconstruction over branchy repeated paths |
| `type-surface-heavy` | Decimal, date, and text aggregate/navigation expressions |
| `metadata-heavy` | DataFusion-only row metadata measures |

`deferred-heavy` and `path-history-heavy` require stateful DEFINE generation
with `cargo mt`.

`--require-feature <name>` makes a run fail when none of its generated queries
contains the named feature. The accepted names are defined by
`QueryFeatureTag::ALL` in [`features.rs`](features.rs) and are printed when an
invalid value is supplied.

`pattern-nested-quantifier` and `pattern-nullable-alternative` report features
of the final AST, including quantifiers inside grouped pattern elements.

TPC-H generation targets `lineitem`. TPC-DS generation selects from the table
profiles in [`data_shape.rs`](generator/data_shape.rs). The generator applies bounded
input limits to combinations whose search space grows quickly. Those limits
are generation policy, not runtime support limits.

## Seeds and saved cases

A query is determined by its seed plus dataset, compatibility mode, precedence
mode, generation profile, and DEFINE grammar. `--define-generation` selects
`static` or `match-aware` and defaults to `match-aware`.
Saved failures, timeouts, and inconclusive results include a reproduction
command with that setting. Re-run it unchanged before reducing a case.

A Trino timeout aborts the run without minimizing or writing a corpus case,
reporting the interrupted SQL and retiring any managed JVM per
[Trino endpoint ownership](../trino_support/README.md#endpoint-ownership).

By default, other failures, timeouts, and inconclusive results are written below:

```text
target/match-recognize-fuzz-corpus/<outcome>/
```

Each SQL file records the seed, profile, dataset, engine selectors, feature
tags, outcome details, and reproduction command. Filenames include the seed,
profile, and a unique suffix, so repeated or concurrent runs preserve earlier
cases. The reproduction command includes any nondefault DataFusion memory limit.
Before writing a case, the fuzzer tries smaller input limits. A failure must
retain the same successful engines and disagreements. Timeouts and inconclusive
outcomes must retain their classification. The file records
the original and minimized limit when minimization succeeds. Small inline
precedence inputs are saved intact.

Use `--no-failure-corpus` to disable writes,
`--failure-corpus <directory>` to choose another root, or
`--no-minimize-failure-corpus` to retain the generated input size.

Timeout classifications distinguish single-engine, all-engine,
baseline-only, comparison-only, and mixed partial outcomes. A timeout is
evidence about the selected engines and limit. It is not a semantic mismatch.
`--allow-timeouts` keeps those reports and saved cases while allowing them at
command exit. Mismatches and inconclusive results without timeouts still fail.
`--fail-fast` continues to stop at the first non-pass outcome.

The local [`fuzz_differential.sh`](../../../ci/scripts/fuzz_differential.sh)
script supplies seeded DataFusion comparison matrices. Its `pr` mode uses a
fixed seed; `nightly` and `nightly-trino` use a dated seed printed at startup.
`FUZZ_SEED`, `FUZZ_ITERATIONS`, and `FUZZ_TIMEOUT` override the defaults.

## Implementation map

- `profile.rs` and `features.rs` define the stable profile and feature names.
- `generator.rs`, `generator/grammar.rs`, `generator/rendering.rs`, and
  `generator/data_shape.rs` construct a
  deterministic query from a seed.
- [Stateful generation](generator/stateful.rs), [tests](tests/stateful.rs), and
  [CLI fuzz cases](../../../match-recognize-devtools/src/cli/fuzz/stateful.rs) cover stateful DEFINEs.
- [`runner.rs`](../../../match-recognize-devtools/src/cli/fuzz/runner.rs) runs
  each iteration and [`outcome.rs`](../../../match-recognize-devtools/src/cli/fuzz/outcome.rs)
  classifies results.
- [`minimizer.rs`](../../../match-recognize-devtools/src/cli/fuzz/minimizer.rs)
  and [`corpus.rs`](../../../match-recognize-devtools/src/cli/fuzz/corpus.rs)
  reduce and save failing, timed-out, and inconclusive cases;
  [`report.rs`](../../../match-recognize-devtools/src/cli/fuzz/report.rs)
  formats summaries and reproduction commands.
