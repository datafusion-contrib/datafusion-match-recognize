# Port a MATCH_RECOGNIZE query

Port a query by preserving its row order, match-selection rules, and observable
output. A construct without an equivalent requires an explicit semantic change,
not a spelling substitution. Start with the [SQL reference](reference.md) and a
small input on which both implementations can run.

## Put matching at the right relational boundary

This extension implements `MATCH_RECOGNIZE` as a table factor:

```sql
SELECT ...
FROM input_table
MATCH_RECOGNIZE (
    ...
)
WHERE ...;
```

Row-pattern recognition inside a window definition has no direct form, and a
parenthesized derived table before `MATCH_RECOGNIZE` does not parse. Move input
calculations and pre-match filters into a named table, view, or CTE (filters
after the clause apply to completed output rows instead), and set
`datafusion.sql_parser.dialect` to `generic`, `oracle`, or `snowflake`. See the
[clause reference](reference.md#clause-form-and-order) for the CTE form.

Preserve `PARTITION BY` and `ORDER BY`, including null ordering and stable
tie-breakers. Physical input order does not resolve tied SQL ordering keys.

## Check DEFINE support

Input-only conditions can use the static runtime after normalization. Running
aggregates, cross-symbol anchors, and match metadata can still depend on the
candidate. See [DEFINE support](reference.md#define-support) and the
[expressions and functions table](reference.md#expressions-and-functions).

## Translate navigation and metadata

Some common names have direct replacements:

| Source form | This extension |
| --- | --- |
| `MATCH_ROW_NUMBER()` | `MATCH_SEQUENCE_NUMBER()` |
| `LAG(expr)` / `LEAD(expr)` in `MEASURES` | `PREV(expr)` / `NEXT(expr)` |
| `FIRST_VALUE(expr)` / `LAST_VALUE(expr)` in `MEASURES` | `FIRST(expr)` / `LAST(expr)` |

Normal SQL window frames operate over the input partition, not over the current
candidate match. Calculate an ordinary window value in the input CTE when that
is the intended behavior.

`CLASSIFIER()` returns the original primary pattern variable. There is no union
variable argument such as `CLASSIFIER(U)`. An outer expression can map several
primary classifier values to one label, but that is an observable rewrite and
must be tested as such.

## Rewrite unsupported selection features

The following forms do not have exact equivalents:

| Source form | Required decision |
| --- | --- |
| Explicit `RUNNING` | Omit it only when it states the source system's ordinary running behavior. |
| Explicit `FINAL` | Rework the measure and compare every row; deleting it can change `ALL ROWS PER MATCH` values. |
| Possessive quantifier | The SQL frontend rejects these spellings. Use a greedy or bounded repeat, or a stricter `DEFINE`, then verify boundaries. |
| `ALL MATCHES` | Decide whether selected overlapping matches using `AFTER MATCH SKIP TO NEXT ROW` satisfy the requirement; the modes are not equivalent in general. |
| Compound `PERMUTE` arguments | Write explicit alternatives, or use `PERMUTE(A, B, C)` when every argument is one variable. |

An optimized `EXPLAIN` plan may display an internal possessive quantifier. That
plan notation is not accepted as a user-selectable SQL mode.

Greedy and reluctant quantifiers keep their spelling and selection preference.
For example, `A+? B` prefers the first successful exit from A, while `A+ B`
prefers to continue A. Both may need to reconsider a repetition choice when
the following pattern fails. Compare nested repetitions and alternations as
well as their final match lengths.

The frontend rejects directly stacked quantifiers such as `A{2}{2}`.
Parentheses make nested repetition explicit: `(A{2}){2}` or `(A+?)+`.
Write `B $` for an end anchor after `B`; quoted `"B$"` names a symbol.
Parenthesize an exclusion after another element, as in `A ({- B -}) C`, and
use `AFTER MATCH SKIP TO LAST B` for a skip to B's last occurrence. The bare
`AFTER MATCH SKIP TO B` form does not parse.

## Replace SUBSET with primary variables

`SUBSET` and union pattern variables are unsupported. Keep primary roles and
calculate measures from the role supplying each value. Repeating a small
measure over those roles is usually safer than changing pattern boundaries
solely to recreate a union name.

This three-stage fall-and-rise pattern reads the starting price in later DEFINEs.

```sql
SELECT custkey, bottom_price, top_price
FROM orders
MATCH_RECOGNIZE (
    PARTITION BY custkey
    ORDER BY order_ts
    MEASURES
        LAST(DOWN.totalprice) AS bottom_price,
        LAST(UP2.totalprice) AS top_price
    ONE ROW PER MATCH
    PATTERN (START DOWN+ UP1* UP2+)
    DEFINE
        START AS TRUE,
        DOWN AS totalprice < PREV(totalprice),
        UP1 AS totalprice > PREV(totalprice)
            AND totalprice <= FIRST(START.totalprice),
        UP2 AS totalprice > PREV(totalprice)
            AND totalprice > FIRST(START.totalprice)
)
ORDER BY custkey;
```

## Compare complete results

Exercise selected start and end rows, classifiers, nulls, match and sequence
numbers, output order, and every measure. Include overlaps, ordering ties, and
empty matches when the source query can produce them. Record intentional
differences beside the application query so later changes do not mistake them
for equivalent translations.

Trino 484 does not select empty matches after the final input row. This matcher
considers that position once per nonempty partition, including after a
non-empty match and for nullable patterns without `$`. For example, `A* $`
with A always false returns one empty match with `ONE ROW PER MATCH` or
`SHOW EMPTY MATCHES`; Trino 484 returns no rows. With unanchored `A*`, both
engines select empty matches at physical input rows, and this matcher selects
one more at the end. Trino's
[empty-match documentation](https://trino.io/docs/current/sql/match-recognize.html#evaluating-expressions-in-empty-matches-and-unmatched-rows)
describes matches with physical starting rows. The
[SQL reference](reference.md#empty-and-unmatched-rows) describes the output
values and empty-input behavior.
