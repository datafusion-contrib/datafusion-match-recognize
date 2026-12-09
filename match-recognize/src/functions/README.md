# `datafusion_match_recognize::functions`

This is an internal (`pub(crate)`) module guide for the DataFusion scalar,
window, and aggregate function objects used to plan and execute
`MATCH_RECOGNIZE` metadata and navigation expressions. Applications do not
access this module directly; install the functions through
`new_match_recognize_context` or, for manual registration, through
`advanced::register_state` in [`datafusion-match-recognize`][crate-root].

## Function Families

| DataFusion family | Registered names | Purpose |
| --- | --- | --- |
| Scalar UDF | `classifier`, `match_number`, `match_sequence_number`, `excluded` | Planning placeholders for match metadata; planning replaces every call with an internal metadata field before physical execution |
| Scalar UDF (internal) | `__mr_partition_float_key`, `__mr_volatile_key` | Internal planning scalar UDFs (`planning::internal_scalar_udfs()`) used in physical plans for canonical float/volatile partitioning and protobuf decoding |
| Window UDF | `first`, `last`, `prev`, `next` | Row-relative navigation used by row-level output |
| Aggregate UDF | `__mr_first_agg`, `__mr_last_agg`, `__mr_prev_agg`, `__mr_next_agg` | Internal logical-offset edge and physical/compound-offset navigation used by collapsed output and stateful paths |

Zero-offset match-level `FIRST` and `LAST` use DataFusion's native `first_value`
and `last_value` aggregates, which are already in DataFusion's default aggregate
registry. The convenience factory aliases in `udaf` (`mr_first_udaf` and
`mr_last_udaf`) are gated behind `test`. Positive
logical-offset `FIRST`/`LAST` use `__mr_first_agg` and `__mr_last_agg`; physical
and compound `PREV`/`NEXT` use `__mr_prev_agg` and `__mr_next_agg`. The custom
aggregate and window adapters use different anchor rows, so they remain separate
implementations. They still share the rules for calculating and checking a
target position. When the anchor or target row is missing, `PREV`/`NEXT` returns
the typed default, or SQL `NULL` when no default was supplied. The same applies
when calculating the target position would overflow.

<a id="boundary"></a>

## Responsibilities

| Implemented here | Implemented elsewhere |
| --- | --- |
| DataFusion signatures and return fields | SQL syntax and context restrictions |
| Default-argument handling and target-position checks | Choosing a window, aggregate, register, or deferred evaluation route |
| Classifier-mask-aware navigation implementations | Match output construction and filtering |
| Internal function factories and registry installation | Mutable match state and physical operator execution |

## Entry Points

These entry points are crate-internal. Applications should use
`new_match_recognize_context` or [`advanced::register_state`][manual-registration]
instead of registering functions directly.

| Internal API | Use |
| --- | --- |
| `register_all` | Install all three families (metadata and `planning::internal_scalar_udfs()` scalar UDFs, navigation UDWFs, and navigation UDAFs) in a `FunctionRegistry`; same-name entries are replaced |
| `udf::functions` | Obtain the four metadata placeholder scalar UDFs (excludes `planning::internal_scalar_udfs()`) |
| `udwf::functions` | Obtain the row-relative navigation UDWF set |
| `udaf::functions` | Obtain the package-owned navigation UDAF set (offset `FIRST`/`LAST` and `PREV`/`NEXT`) |
| `udf`, `udwf`, `udaf` | Access the individual internal function factories |

The [support matrix][support] lists the accepted SQL arguments, contexts,
defaults, offsets, and symbol qualification. The [planning reference][planning]
explains how the planner normalizes calls and chooses their implementations.
Internal module comments live in [`mod.rs`](mod.rs) and its submodules.

Run `cargo test -p datafusion-match-recognize --lib functions::` and
`cargo sqltest execution/synthetic/clause/metadata_navigation` from the
workspace root for package tests and navigation SQL coverage.

[crate-root]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/match-recognize/README.md
[manual-registration]: https://docs.rs/datafusion-match-recognize/latest/datafusion_match_recognize/advanced/fn.register_state.html
[planning]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/planning/README.md
[support]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/sql/reference.md#expressions-and-functions
