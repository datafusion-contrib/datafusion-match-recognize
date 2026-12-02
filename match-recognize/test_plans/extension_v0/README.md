# MATCH_RECOGNIZE Extension V0 Test files

These reviewed JSON test files define the external Substrait inputs used by the
tests. The runner constructs a `substrait::proto::Plan` from each document,
encodes the extension payload as Protobuf bytes, and imports the Plan object
through `from_substrait_plan_with_match_recognize`. Import decodes those payload
bytes and plans the surrounding relations.

The test files do not use SQL and do not call the Substrait exporter. Binary plans
may be generated for local debugging, but reviewed test files stay in JSON.

## DEFINE support

Stateful DEFINE requests and their execution error cases live under
`match_aware/plans/`. Positive cases declare
`match_recognize.match_aware_defines_v1` in the payload. The runner checks
that marker against the shared schema-aware DEFINE requirement analysis.

The `S` counterparts use static Boolean input predicates to cover equivalent
pattern and output contracts.

## Positional References

Valid payloads declare `match_recognize.positional_field_refs_v2` while keeping
schema version 0. An `input_field` expression uses a zero-based `index`; a
`pattern_field` uses `input_field` with its symbol. Ordinal 0 is valid. The
former name-reference fields are reserved. Missing feature declarations or
out-of-range ordinals are rejected.

## NULL input coverage

The NULL cases use case-local tables. Static cases make NULL sort placement,
UNKNOWN DEFINE rejection, aggregate NULL handling, and PREV defaults observable.
The optional aggregate case also checks candidate SUM over mixed and all-NULL
inputs. Expected rows are authored in the manifest without SQL or exporter
round trips.

## Test file expectations

The manifest selects each reviewed plan and supplies its input tables, expected
schema and rows, or expected error stage and message. The plan JSON
owns the wire URL, schema version, and required-feature declarations.

The runner verifies unique plan paths, exact coverage of the plan files, and
schema-aware DEFINE requirements before selecting executions. Negative plans
observe errors from complete-plan import or execution; they do not substitute a
detail-only precheck for importer rejection. Error stages are `import` and
`execution`. These test files check this adapter's behavior; they do not certify
another engine's support.
