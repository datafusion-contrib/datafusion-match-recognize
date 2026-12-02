# Substrait Import and Export

Substrait is a Protobuf format for exchanging query plans. Most applications
can ignore this page and submit SQL through the normal facade. Use this
extension when a plan must cross a process or storage boundary without being
converted back to SQL text.

This repository defines a package-specific `MATCH_RECOGNIZE` relation because
the portable Substrait standard has no equivalent relation. Another producer
or consumer must explicitly implement this extension. Generic Substrait
support alone is not enough to read it.

Enable `datafusion-match-recognize`'s `substrait` Cargo feature for application
use. The [module entry points](../../match-recognize/src/substrait/README.md#entry-points)
cover complete-plan import/export and integrations that already handle the
surrounding Substrait plan. This page describes the messages those APIs exchange.

## Wire Format

The relation is encoded as an `ExtensionSingleRel`. Its `detail` field contains
a Protobuf `Any` value with:

- package `io.github.datafusion_contrib.match_recognize.v0`;
- type URL
  `type.googleapis.com/io.github.datafusion_contrib.match_recognize.v0.MatchRecognizeRel`;
- schema version `0`.

The `io.github.datafusion_contrib` text is a frozen wire identifier, not a
statement about this project's ownership. Existing and newly exported V0
payloads use that exact identifier for compatibility. Any replacement would
need a new, versioned wire format and explicit import support. Changing the
string in place would make existing payloads unreadable.

The Protobuf definition is
[`match_recognize.proto`](../../match-recognize/proto/match_recognize.proto).
The `substrait` module encodes, decodes, and validates this data. Importing
a payload does not invoke the SQL parser.

### Version Axes

Separate version markers describe the relation format and its supported features:

| Marker | Scope |
| --- | --- |
| type URL and schema version `0` | The package-specific relation message and field meanings |
| `match_recognize.extension_v0` | Base capability required by every payload |
| `match_recognize.positional_field_refs_v2` | Source columns use input ordinals; both semantic-node output boundaries carry source ordinals and prepared window expressions |
| `match_recognize.match_aware_defines_v1` | Residual stateful DEFINE semantics after shared normalization |
| `match_recognize.reluctant_quantifiers_v1` | The pattern contains a reluctant repetition quantifier |
| `match_recognize.logical_navigation_offset_v1` | A `FIRST` or `LAST` navigation expression specifies a logical offset argument |
| `match_recognize.compound_navigation_v1` | A `PREV` or `NEXT` navigation expression directly wraps `FIRST` or `LAST` |
| `match_recognize.distinct_from_v1` | A source expression uses `IS DISTINCT FROM` or `IS NOT DISTINCT FROM` with matcher-specific operands |
| `match_recognize.datafusion_match_sequence_number` | Required when a source expression uses `MATCH_SEQUENCE_NUMBER()` |
| `match_recognize.datafusion_excluded` | Required when a source expression uses `EXCLUDED()` |
| `match_recognize.datafusion_semantic_one_row_v2` | Current typed semantic-node summary encoding emitted by this package |
| `match_recognize.datafusion_window_modifiers_v1` | Required for row-stream and one-row semantic nodes, even when no windows use modifiers |
| Substrait plan version | The surrounding standard Substrait plan; it does not replace this extension's own markers |

Import checks every declared feature. Changes to a feature's meaning require
a new marker, so existing V0 identifiers keep their meaning.

Greedy and possessive repetition enum values retain their existing wire numbers.
The codec can decode possessive values for inspection, but executable import
rejects them: they are internal optimizer markers rather than supported source
quantifiers. This applies to every possessive family, including fixed counts
and markers nested inside groups or alternatives. Export retains the canonical
source pattern before optimizer promotion, so ordinary optimized queries still
round-trip without exporting these markers.

Reluctant variants use values 15–21 and require
`match_recognize.reluctant_quantifiers_v1`, including fixed-count variants such
as `{2}?`. Export adds this marker when any nested pattern uses a reluctant
quantifier. Import rejects reluctant variants without the marker, and older
consumers reject the unsupported required feature. Each variant preserves its
lower and upper bounds; unused bound fields must remain zero.

## DEFINE support and inspection

Substrait supports static and stateful queries, including aggregate and
navigation MEASURES. The marker
`match_recognize.match_aware_defines_v1` identifies the normalized DEFINE
requirements of the serialized source. MEASURES do not trigger that marker.

Enabling Substrait does not enable this package's SQL adapter. Its pinned
upstream adapter does require DataFusion's SQL dependency; see the
[module dependency boundary](../../match-recognize/src/substrait/README.md).

Executable import recomputes requirements after shared normalization at all
three boundaries: complete plan, row-stream node, and one-row node. Residual
stateful DEFINEs must declare the marker. Import also validates the
normalized source and extension payload.

Low-level detail decoding is inspection: it recognizes the marker and reports
`declares_match_aware_defines`. Executable planning validates admission.
External stateful test files live under
[`match-recognize/test_plans/extension_v0/match_aware/`](../../match-recognize/test_plans/extension_v0/match_aware).

Planning retains normalized source DEFINE requirements with the bound source,
using the caller's function context. Export reads those requirements even when
later pruning removes candidate-state work from the executable program.

## Importing a Relation

Import performs three main steps:

1. Check the `ExtensionSingleRel`, type URL, schema version, required features,
   and input relation.
2. Decode and validate the pattern, expressions, measures, output settings, and
   schema as a `BoundMatchSpec`.
3. Pass that bound source description to the planner, which does not depend on
   SQL parser types.

The importer does not accept parser nodes or the internal `__mr_*` columns
created by later planning.

The `semantic_node` field distinguishes two payload shapes:

- Repository exports set it to `true`. Import rebuilds only the logical
  `MatchRecognize` node at that position. Ordinary Substrait relations around
  the extension perform final output calculations.
- External V0 payloads without the flag are interpreted as complete source
  plans, including the final output calculations.

Standard parent relations address semantic-node fields by ordinal, so import
validates their field count, types, and nullability. Because upstream Substrait
relations drop intermediate column aliases and `SubqueryAlias` qualifiers (for
example across chained `MATCH_RECOGNIZE` nodes or projections/CTEs aliasing
`__mr_*` source columns or qualifiers), semantic-node import re-aliases
positional input columns with reserved `__mr_*` names or qualifiers before
planning. Complete source payloads (`semantic_node = false`) require valid
source input names and exact output field names.

Output contracts check nested nullability, represented struct field names,
decimal precision and scale, and timestamp units and timezone presence.
Utf8 and Utf8View remain compatible representations. The wire format does not
retain a timezone name, list element or map entry field names, or map sortedness;
validation does not require those Arrow details to match.

Current exports set `semantic_node_finalizes_one_row` and require
`match_recognize.datafusion_semantic_one_row_v2` whenever the semantic node
itself emits one summary row per match. Import preserves the representative
input row and stable summary fields at that boundary. A node requesting
`COUNT(*)` and a supported `SUM(column)` can finalize both values directly.
For a legacy one-row node requesting an unsupported measure such as a distinct
sum, import groups the selected rows and reconstructs the requested fields.
Current SQL plans export that grouped aggregate as a standard relation.
The finalization flag must agree with this required feature. Row-stream
boundaries omit it and retain their source rows-per-match mode.

Current exports identify source fields by zero-based ordinals into the
`ExtensionSingleRel` input: `SourceExpression.input_field` for ordinary columns
and `PatternFieldRef.input_field` for symbol-qualified values. The positional
feature is required for every payload. Source names are not accepted on the wire.
Both semantic-node boundaries require this marker and carry retained source
passthrough ordinals, followed by generated fields. Import uses these identities
even when the output field count already matches; equal names and types do not identify equal values.
An empty retained-source list is valid for summary-only output.
Retained prepared window fields carry their full source-based window expression
and output position. Retained one-row summary fields carry their canonical
aggregate identity (`summary_output_fields`) and output position so import
aligns summary slots by identity rather than ordinal suffix even when upstream
optimizations or input sanitization change `COUNT` folding. Import compares
those expressions with the rebuilt outputs; display names containing source
aliases or ordinal suffixes are not stable identities.

## Exporting a Plan

Export handles every logical `MatchRecognize` node, including nodes nested
inside a larger logical plan. The node's immutable `BoundMatchSource` supplies
the checked `BoundMatchSpec`. Export derives the source relation from the node's
current input, preserving supported optimizer and host changes such as filters.
Standard Substrait relations encode the surrounding output operators.
In plans containing a matcher, the adapter records the built-in substring
implementation as `__mr_builtin_substr` in source calls and function anchors.
Registry calls named `substr` retain their exact lookup key, including quoted
case variants and calls in surrounding output expressions. Complete plans
without a matcher use DataFusion's standard substring function encoding.

If a node has no `BoundMatchSource`, export rejects it. Reconstructing source
meaning from physical expressions or generated columns would be ambiguous.
The [`export_input`](../../match-recognize/src/substrait/export.rs) helper removes
safe preparation projections and windows. It preserves source boundaries such
as filters, limits and aliases, and recovers required source columns when a
preparation projection has pruned them. Custom producers must serialize this
same relation alongside `encode_match_recognize_detail`, because the detail's
field ordinals refer to its schema.

Prepared-expression checks first apply DataFusion type coercion and, when
expressions still differ, run DataFusion's `ExprSimplifier` over safe,
non-fallible subtrees together with Boolean identity folding (`AND true` /
`OR false`). Safe subtrees cover bound columns, lossless integer and
`Float32 -> Float64` widening casts on bound columns, comparisons, Boolean
connectives and null/truth tests, `BETWEEN`, `IN` lists, and pure literal
expressions (including `Volatility::Immutable` scalar functions on pure literal
arguments). Volatile or stable functions, function calls over non-literal
arguments, and fallible casts are excluded from simplification.

Some rewrites remain unsupported. Filtering above prepared navigation can
change what LAG or LEAD sees when the source specification is rebuilt. Changing
a value while retaining its old prepared predicate can also change matches.
Export rejects these shapes, and source references that cannot be recovered,
instead of falling back to the original captured input. Positional output
identities preserve pruned or reordered selections within the source, metadata,
and classifier groups in either semantic-node form. Source passthroughs must
precede prepared passthroughs, and the matcher output groups retain their order;
interleaving these groups is rejected.

A structured `CAST` stores its target as a bare Substrait type, without field
names or metadata. Export rejects a target that would decode differently, such
as `STRUCT<x BIGINT>` instead of `STRUCT<c0 BIGINT>`, or a list with
non-nullable elements.

Correlated references and lambdas use the native DataFusion codec helpers.
A known boundary in the pinned upstream adapter remains: correlated plans over
repeated `VALUES` inputs can fail imported-plan optimization with ambiguous
`column1` references after ordinary aliases are reconstructed. Named-table
correlation is covered by the package's round-trip tests; no local alias-repair
layer is added.

## Window Modifiers in DataFusion 56

> [!NOTE]
> On the `0.55.0` / DataFusion `55.3.0` release line (`branch-55`),
> `datafusion-substrait 55.3` lacks DataFusion `56`'s window modifier codecs
> (`FILTER`, `DISTINCT`, `IGNORE NULLS`), `OuterReferenceColumn` support for
> correlated subqueries, and simple-`CASE` summary normalization. Core
> Substrait plan interchange works; full window-modifier support requires
> DataFusion `56`.

The general Substrait window-expression codec in DataFusion 56.0.0 preserves
`DISTINCT` and frame bounds, but rejects `FILTER` and null treatment. Those
remaining modifiers can affect query results, so an export must never silently
omit them.

For repository exports (`semantic_node = true`), the payload therefore:

- declares the required feature
  `match_recognize.datafusion_window_modifiers_v1`;
- delegates arguments, partitioning, ordering, frame bounds, and `DISTINCT` to
  DataFusion's standard window codec;
- wraps only windows with `FILTER` or explicit null treatment in this package's
  versioned window format;
- uses validated private options for the exact filter expression and null
  treatment.

Windows using only `DISTINCT` use the standard codec. A private wrapper requires
`FILTER` or explicit null treatment; a wrapper without either modifier is rejected.

A consumer that does not support the required feature and wrapper must reject
the plan.

The v1 wrapper accepts only the standard fields that the pinned DataFusion codec
can preserve exactly:

- use modern `arguments`; deprecated `args` must be empty;
- phase may be `UNSPECIFIED`, as emitted by the pinned DataFusion codec, or the
  complete phase `INITIAL_TO_RESULT`;
- `output_type`, when present, must match the canonical wire type inferred
  after restoring the window modifiers, including nested nullability and type
  variations;
- every window sort must contain an expression and one of the four explicit
  ascending/descending and nulls-first/nulls-last directions.

Comparison-function sorts and incomplete sort descriptions are rejected before
the general DataFusion codec is called. The codec rejects explicit partial and
unknown aggregation phases.
Mismatched output types are rejected after decoding; their declarations never
override the inferred result. New DataFusion exports include the output type,
and imports continue to accept wrappers that omit it.

## Input That Is Rejected

Import rejects malformed or ambiguous data, including:

- a missing detail value, input relation, schema version, or base required
  feature;
- an unknown type URL, schema version, or required feature;
- unsupported `ExtensionSingleRel.common.emit` behavior;
- an invalid combination of pattern, sort, output, navigation, aggregate, or
  feature settings;
- an expression or ordinary Substrait plan shape that DataFusion's adapter
  cannot preserve.

Source expressions follow these rules:

- Ordinary source columns use `input_field` ordinals. Symbol-qualified values
  use `pattern_field` with a symbol and input ordinal.
- Every payload requires the positional feature. Missing or out-of-range
  ordinals are rejected.
- `wildcard_symbol` means only `COUNT(symbol.*)`. It has no positional
  arguments and cannot use `DISTINCT`.

Native ONE ROW projection pruning may retain generated fields. Retained source
ordinals preserve column identity after pruning, reordering, or alias loss.

Unsupported import or export must return an error instead of changing which
row patterns match.

Extension detail enforces four separate import budgets:

- 16 MiB maximum encoded detail size;
- 16,384 wire fields across the top-level detail message and inspected
  repeated-expression fields, including empty or unknown-only elements;
- 16,384 recognized source-expression kind fields (repeated kind fields count
  toward this limit, including fields merged into an existing expression);
- 256 levels of source-expression nesting.

Because the wire-field budget is enforced independently, staying under 16,384
recognized source-expression kind fields does not guarantee admission when a
payload contains excessive empty or unknown-only repeated elements. These import
limits allow expressions that exceed the Typed VM's budget to reach ordinary
execution. They leave the VM budget unchanged. Other Protobuf messages retain
their codec's recursion limit.

## What “Portable” Means Here

The package-specific V0 message can encode more features than two independent
engines necessarily implement in the same way. A plan is portable only when both
adapters preserve its output schema, rows-per-match mode, metadata, defaults,
and error behavior as well as its pattern.

The current common subset does not include DataFusion-specific metadata such
as `MATCH_SEQUENCE_NUMBER()` and `EXCLUDED()`. `ALL ROWS PER MATCH` is portable
only when empty-match handling is omitted or explicitly uses
`SHOW EMPTY MATCHES`. A mode another adapter cannot reproduce remains outside
the portability claim even if the message can encode it.

Proposals for standard Substrait support and work on other engines belong in
their upstream issue trackers and repositories. This repository documents and
tests only the package-specific format it executes.

## Validation

| Check | What it covers |
| --- | --- |
| `cargo test -p datafusion-match-recognize --all-features --lib substrait::` and `cargo sqltest --substrait execution/synthetic` | Package tests, accepted and rejected external-input test files, and SQL → logical plan → export → import → execution round trips. |
| [`test_plans/extension_v0/`](../../match-recognize/test_plans/extension_v0) | Readable payloads compiled into complete Protobuf plans without using SQL or this repository's exporter. |
