# `datafusion_match_recognize::substrait`

This module imports and exports this project's private Substrait extension for
`MATCH_RECOGNIZE`. It preserves a source-level request without passing through
SQL text and then uses the same SQL-independent planning path as the SQL
adapter.

`MATCH_RECOGNIZE` is not represented by a portable standard Substrait relation.
A consumer must explicitly recognize this package's type URL, schema version,
and required-feature declarations.

<a id="boundary"></a>

## Inputs, Output, and Responsibilities

| Item | Description |
| --- | --- |
| Wire form | A versioned Protobuf payload in an `ExtensionSingleRel`; the schema is [`match_recognize.proto`][schema] |
| Semantic form | The planning module's checked `BoundMatchSpec` and `BoundMatchSource` |
| Implemented here | Payload encoding and validation, package-specific expression wrappers, logical-plan import/export, and external-input test files |
| Implemented elsewhere | SQL parsing, semantic planning, standard Substrait relation behavior, and adapters maintained by other engines |
| Failure rule | Unsupported or ambiguous input returns an error; import or export must not silently change match semantics |

The importer and exporter pass ordinary `BoundMatchExpr::InputExpr` subtrees
to DataFusion's native expression codec. They handle mixed expressions
themselves because the codec accepts and returns `Expr`, which cannot represent
matcher-specific leaves. Supplying a schema or extension-anchor context does
not remove that limitation.

Ordinary surrounding plans preserve outer-query and lambda scopes through
DataFusion's codecs. Matcher expressions follow the bound-source validation
rules described in the [Substrait reference][reference].

## Entry Points

| API | Use |
| --- | --- |
| `to_substrait_plan_with_match_recognize` | Export a complete DataFusion logical plan using the package producer |
| `from_substrait_plan_with_match_recognize` | Import a complete plan using the package consumer |
| `encode_match_recognize_detail` | Encode one logical `MatchRecognize` node into extension detail |
| `export_input` | Derive the current source relation to export alongside extension detail |
| `decode_match_recognize_detail` | Decode and validate extension detail against an input schema |
| `MatchRecognizeSubstraitProducer`, `MatchRecognizeSubstraitConsumer` | Compose package handling with DataFusion's general Substrait traversal |
| Public feature and schema constants | Identify the exact wire contract supported by this module |

Decoded details identify whether the relation represents a complete output plan,
a matcher row stream, or a matcher node that finalizes one row per selected match.

Enable the `substrait` feature on [`datafusion-match-recognize`][crate-root] to
expose `datafusion_match_recognize::substrait`. Interchange integrations that
need the producer or consumer types directly import them from the same module.

`datafusion-match-recognize` exposes SQL and Substrait as separate adapter
features. Both adapters support static and stateful DEFINEs. The pinned
upstream `datafusion-substrait` crate nevertheless enables DataFusion's SQL
feature, so this adapter's dependency graph includes a parser even when import
never uses it. A parser-free installation disables both SQL and Substrait.

The [Substrait import/export reference][reference] defines the wire fields,
required features, accepted plan shapes, rejection behavior, portability
boundary, and test files. [Query lifecycle][planning] explains where imported
requests join the ordinary logical-planning path.

Run `cargo test -p datafusion-match-recognize --all-features --lib substrait::` and
`cargo sqltest --substrait execution/synthetic` from the workspace root for
package tests, external-input test files, and SQL-to-plan round trips.

The E2E schema conformance test (`substrait_schema_conformance`) compares the
wire declarations with Prost output from the `.proto` schema, including tags,
types, presence, oneofs, and enum numbers. This keeps the schema authoritative
while retaining the custom bounded `SourceExpression` decoder, without requiring
`protoc` for default-feature builds of `datafusion-match-recognize`.

[crate-root]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/match-recognize/README.md
[planning]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/query_lifecycle.md#resolve-names
[reference]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/docs/substrait/README.md
[schema]: https://github.com/datafusion-contrib/datafusion-match-recognize/blob/main/match-recognize/proto/match_recognize.proto
