# Integrate with a DataFusion application

Add the extension to an existing Rust application after the checked repository
example runs. The application must use the same DataFusion source and revision
as the extension; matching version numbers from different Cargo sources still
produce incompatible Rust types.

## Pin compatible dependencies

The current checkout depends on the official Apache DataFusion `56.0.0` release
from crates.io (using registry Arrow `60.2.0`, accessed through
`datafusion::arrow`).

DataFusion `56.0.0` validates sort pushdown against the matcher's input and output
ordering requirements, so compatible sorts can be shared. It also preserves
required sorts over generated match values and above parallel merges.
[Sort pushdown #26118](https://github.com/apache/datafusion/pull/26118) ·
[Fetched merge ordering #27331](https://github.com/apache/datafusion/pull/27331) ·
[Matcher contract](planning/README.md#matcher-sort-pushdown)

Add the published extension from crates.io alongside the matching DataFusion
release:

```toml
[dependencies]
datafusion = { version = "56.0.0", default-features = false }
datafusion-match-recognize = "0.56.0"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Commit the application's `Cargo.lock` and use `--locked` for reproducible builds.
When updating dependencies, check for duplicate DataFusion or Arrow core types:

```bash
cargo tree --locked -i datafusion
cargo tree --locked -i arrow-array
cargo tree --locked -d
```

Arrow `Union` data is unsupported, including nested and encoded forms, pending
[upstream issue #11598](https://github.com/apache/arrow-rs/issues/11598).
The [SQL reference](sql/reference.md#arrow-union-data) defines this restriction
for all planning entry points. Ordinary SQL `UNION` remains available.

To develop against a local checkout or test an unreleased Git revision, replace
the `datafusion-match-recognize` entry and read the documentation from that same
revision:

```toml
# Local checkout
datafusion-match-recognize = { path = "../datafusion-match-recognize/match-recognize" }

# Or a specific Git commit
datafusion-match-recognize = { git = "https://github.com/datafusion-contrib/datafusion-match-recognize", rev = "<commit-sha>" }
```

The repository [status table](../README.md#status) records the current DataFusion
and Rust baselines and package availability.

## Choose SQL and plan exchange features

`datafusion-match-recognize` enables `sql` by default, which adds DataFusion
SQL support and the relation planner for `MATCH_RECOGNIZE`. Disable default
features when your application constructs plans without SQL, and include
`features = ["sql"]` if it also accepts SQL text.

Enable `substrait` independently to exchange plans using the package's
Substrait extension. Its pinned upstream dependency enables DataFusion SQL
transitively, while the crate's relation planner still requires `sql`.
With both adapter features disabled, the dependency graph has no SQL parser.
[Cargo features](../match-recognize/README.md#cargo-features)

## Install the extension once

Create the builder that your application needs, then pass it to
`new_match_recognize_context`:

```rust
use datafusion::execution::SessionStateBuilder;
use datafusion_match_recognize::new_match_recognize_context;

let builder = SessionStateBuilder::new().with_default_features();
let ctx = new_match_recognize_context(builder)?;
```

The installer builds a new `SessionContext`; it does not modify an existing
context in place. Use the returned context for table registration, planning,
and execution. It preserves the supplied configuration and other builder
fields, but it does not add DataFusion's default features itself.

Install the extension once while constructing the session. Repeated
installation replaces its named functions but adds duplicate optimizer rules
and, when SQL support is enabled, duplicate relation planners.

The complete checked application remains
[`quickstart.rs`](../match-recognize/examples/quickstart.rs). The
[`new_match_recognize_context` installer Rustdoc](../match-recognize/src/lib.rs)
is the authority for registration order, replaced function names, and errors.

## Preserve existing session state

Choose the builder constructor that matches the state your application already
has:

| Existing value | Builder |
| --- | --- |
| `SessionConfig` | `SessionStateBuilder::new().with_default_features().with_config(config)` |
| `SessionState` | `SessionStateBuilder::new_from_existing(state)` |
| `SessionContext` | `SessionStateBuilder::new_from_existing(ctx.state())` |

Insert `MatchRecognizeConfig::default()` into `SessionConfig` before creating
the builder when the application needs custom matcher options or SQL
`SET match_recognize.*` commands. Defaults require no explicit configuration.

The convenience installer replaces a query planner already configured on the
builder. Applications with a custom planner must compose the physical extension
planner and use the preserving installation path. The compiled
`advanced::query_planner_with_extensions` example in
[`match-recognize/src/lib.rs`](../match-recognize/src/lib.rs) shows the complete
sequence. The advanced hooks are unstable, must each be called once, and do not
roll back earlier registrations when a later registration fails.

The normal installer and `advanced::configure_builder` append the extension's
physical optimizer rule. When preserving a custom query planner, also append
`advanced::physical_optimizer_rule()` with the builder's
`with_physical_optimizer_rule` method, as in that example.

## Diagnose integration failures

Use the symptom to choose the first check:

| Symptom | Check |
| --- | --- |
| Cargo reports incompatible DataFusion types | Run `cargo tree -i datafusion` and confirm a single DataFusion `56` crates.io release is in use. |
| Cargo reports incompatible Arrow arrays or schemas | Run `cargo tree -i arrow-array` and `cargo tree -d`; use compatible registry versions without duplicate Arrow core types. |
| Planning rejects an Arrow Union type | Use input and expression types without Arrow `Union`, including nested or encoded Union values. See the [type restriction](sql/reference.md#arrow-union-data) and [upstream issue #11598](https://github.com/apache/arrow-rs/issues/11598). |
| Parsing stops at `MATCH_RECOGNIZE` | Place the clause after a named table, view, or CTE, before `WHERE`. A parenthesized derived-table input does not parse. Use the `generic`, `oracle`, or `snowflake` dialect. |
| Planning reports `Unsupported ast node ... in create_relation` | Confirm that the crate's `sql` feature is enabled and its relation planner is installed in the context used for the query. |
| Physical planning does not recognize the match node | Run the query on the returned context; custom planners must include the extension planner. |
| Results change with partitions or batches | Give every partition a deterministic match order by adding stable `ORDER BY` tie-breakers. |
| Host functions change or planner rules repeat | Review name collisions and confirm that installation happens once. |

Inspect a configured query through the same context:

```rust
let explain_sql = format!("EXPLAIN {query}");
ctx.sql(&explain_sql).await?.show().await?;
```

A planned query contains `MatchRecognizePatternExec` in its physical plan.
`EXPLAIN ANALYZE` executes the query and adds runtime observations. The
[plan-reading guide](explain.md) explains the matcher-specific plan, and the
[troubleshooting guide](troubleshooting.md) connects failures to the relevant
stage.
