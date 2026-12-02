# Write row patterns

`MATCH_RECOGNIZE` treats each ordered input partition as a sequence of rows.
`PATTERN` describes the sequence to find, while `DEFINE` states when a row may
play each role in that sequence. The remaining clauses decide how to order the
input, expose a selected match, and resume the search.

The [first-query walkthrough](../getting_started.md) provides a complete
executable example. This chapter explains how ordering, row roles, selection
preferences, output, and skip rules work together.

## Establish the sequence

`PARTITION BY` creates independent streams and `ORDER BY` defines row order
inside each stream:

```sql
PARTITION BY ticker
ORDER BY event_time, event_id
```

Every navigation, match boundary, and skip decision uses this order. Physical
input order does not break SQL ties. Add stable tie-breakers whenever equal
ordering values must produce repeatable matches.

Without `PARTITION BY`, the complete input is one logical partition. Without a
deterministic `ORDER BY`, relative row order is unspecified.

## Give rows meaningful roles

A pattern variable names a role, not a new input column. This pattern asks for
one or more falling prices followed by one or more rising prices:

```sql
PATTERN (DOWN+ UP+)
DEFINE
    DOWN AS price < PREV(price),
    UP AS price > PREV(price)
```

The current row may play `DOWN` when its price is lower than the preceding
ordered row. `+` repeats a role one or more times. Other supported quantifiers
express optional, unbounded, and bounded repetition; the exact forms are in the
[SQL reference](reference.md#row-patterns).

`DEFINE` conditions can also use navigation and aggregates over the sequence
collected so far. The following example accepts the proposed row only while the match remains within both limits:

```sql
PATTERN (ITEM+)
DEFINE
    ITEM AS COUNT(ITEM.*) <= 5
         AND SUM(ITEM.quantity) <= 500
```

The count and sum include the row currently being considered. The first row
that would exceed either limit does not join the match.

## Understand which valid match wins

Matching considers possible start positions in order. At one start, several
paths can remain possible at once. A completed path is not necessarily selected
immediately because a preferred path may still succeed.

Quantifiers are greedy by default. In `A+ B`, the matcher prefers to assign
more rows to `A`, but it must leave a row for `B`. Add `?` to prefer fewer
repetitions: `A+? B` leaves `A` as soon as `B` and the remaining pattern can
succeed. It still consumes more `A` rows when the shorter attempt fails.

For values `1, 0, 2, 0`, with A always true and B accepting zero, the default
skip rule produces:

| Pattern | Selected input rows |
| --- | --- |
| `A+ B` | 1–4 |
| `A+? B` | 1–2, then 3–4 |

This is useful when a pattern should end at the first qualifying closing event.
In an alternation such as `A | B`, the left branch has priority when both
branches can match at the same start. Parentheses determine grouping.
Reluctance changes repetition preference; it does not override branch order.

These preferences determine the selected match. They are separate from the
skip rule, which determines where the next search begins.

## Inspect or summarize a match

Use row-level output while developing a pattern:

```sql
MEASURES
    CLASSIFIER() AS role,
    MATCH_NUMBER() AS match_no,
    MATCH_SEQUENCE_NUMBER() AS row_no
ALL ROWS PER MATCH
```

`CLASSIFIER()` shows the role assigned to each row. `MATCH_NUMBER()` groups
selected matches within a partition, and `MATCH_SEQUENCE_NUMBER()` numbers the
rows inside one match.

Once the boundaries are correct, `ONE ROW PER MATCH` can summarize the same
selected rows:

```sql
MEASURES
    FIRST(DOWN.event_time) AS start_time,
    LAST(DOWN.event_time) AS bottom_time,
    LAST(UP.event_time) AS end_time,
    COUNT(*) AS matched_rows
ONE ROW PER MATCH
```

Changing the output mode does not itself change which input rows form the
match. `MEASURES` controls the values projected from that match.

## Choose whether matches may overlap

After a non-empty match, the default `AFTER MATCH SKIP PAST LAST ROW` resumes
after its final row. No row from that match can appear in the next one.

`AFTER MATCH SKIP TO NEXT ROW` resumes one row after the previous match began.
This permits later matches to reuse rows:

```sql
AFTER MATCH SKIP TO NEXT ROW
PATTERN (DOWN+ UP+)
```

For the five prices `120, 95, 90, 98, 105` at timestamps 1–5, both rules
first select rows 2–5. `TO NEXT ROW` then searches from row 3 and selects
rows 3–5 as a second match:

![For prices 120, 95, 90, 98 and 105, PAST LAST ROW selects rows 2–5 once. TO NEXT ROW selects rows 2–5 and then overlapping rows 3–5. Row 1 supplies context.](../diagrams/skip-overlap.svg)

The second match's first DOWN row still compares its price with row 2.
Unqualified `PREV(price)` follows input order even when the previous input
row lies outside the current match.

Named skip forms resume at the first or last occurrence of a role. They fail
when the selected role is absent or would not advance beyond the match's first
row. The [SQL reference](reference.md#empty-and-unmatched-rows) explains empty
matches and lists named-skip failures with the
[clause defaults](reference.md#ordering-and-output).

## Separate input filtering from result filtering

`MATCH_RECOGNIZE` follows a named table, view, or CTE in `FROM`. Filter rows in
the input CTE to change the sequence presented to the matcher (for example,
keeping only accepted `events`), or place `WHERE` after `MATCH_RECOGNIZE` to
filter completed matches without altering the input sequence (for example,
`WHERE match_length >= 3`).

The pinned SQL parser requires that named input; it cannot place the clause
after a parenthesized derived table. The [clause reference](reference.md#clause-form-and-order)
shows the CTE workaround and supported SQL dialects.

The [query recipes](recipes.md) apply this model to sessions, transfers, and
alerts. The [porting guide](porting.md) covers constructs whose spelling or
semantics differ in other implementations.
