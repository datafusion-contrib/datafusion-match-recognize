# Run your first row-pattern query

The repository includes a complete DataFusion application that installs the
extension, registers nine rows, runs a `MATCH_RECOGNIZE` query, and checks every
result value. Run this first example directly from a checkout, or add
`datafusion-match-recognize = "0.55.0"` from crates.io as shown in
[Application integration](integration.md).

From the repository root:

```bash
cargo run -p datafusion-match-recognize --example quickstart
```

The command prints three matches and exits successfully. Its source is
[`match-recognize/examples/quickstart.rs`](../match-recognize/examples/quickstart.rs).

No extra Cargo features are needed: row-local comparisons, `PREV`/`NEXT`
navigation, and running aggregates in `DEFINE` and `MEASURES` all work out of
the box. See the [runtime overview](runtime/README.md) for how queries execute.

## The input and the question

The example registers one ticker with these prices:

| `ts` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `price` | 120 | 95 | 90 | 98 | 105 | 101 | 108 | 99 | 111 |

The query finds every run of falling prices followed by a run of rising
prices. It returns one summary row for each match:

```sql
SELECT
    ticker,
    start_ts,
    bottom_ts,
    end_ts,
    start_price,
    bottom_price,
    end_price,
    match_no
FROM ticks
MATCH_RECOGNIZE (
    PARTITION BY ticker
    ORDER BY ts
    MEASURES
        FIRST(DOWN.ts) AS start_ts,
        LAST(DOWN.ts) AS bottom_ts,
        LAST(UP.ts) AS end_ts,
        FIRST(DOWN.price) AS start_price,
        LAST(DOWN.price) AS bottom_price,
        LAST(UP.price) AS end_price,
        MATCH_NUMBER() AS match_no
    ONE ROW PER MATCH
    AFTER MATCH SKIP PAST LAST ROW
    PATTERN (DOWN+ UP+)
    DEFINE
        DOWN AS price < PREV(price),
        UP AS price > PREV(price)
)
ORDER BY ticker, match_no;
```

`PARTITION BY` separates the ticker streams, and `ORDER BY` establishes the
sequence within each stream. `PATTERN (DOWN+ UP+)` requires one or more rows in
the `DOWN` role followed by one or more rows in the `UP` role. The `DEFINE`
conditions decide which role the current row can play by comparing its price
with the previous ordered row.

The first input row has no previous price, so neither comparison is true. Rows
2 and 3 then satisfy `DOWN`; rows 4 and 5 satisfy `UP`. The next falling price
ends that match. `FIRST` and `LAST` reduce its assigned rows to the values in
the first result row. Because the skip rule resumes after the match, matching
continues at row 6.

The checked result is:

| ticker | start_ts | bottom_ts | end_ts | start_price | bottom_price | end_price | match_no |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACME | 2 | 3 | 5 | 95 | 90 | 105 | 1 |
| ACME | 6 | 6 | 7 | 101 | 101 | 108 | 2 |
| ACME | 8 | 8 | 9 | 99 | 99 | 111 | 3 |

![The nine input prices form three DOWN+ UP+ matches: rows 2–5, rows 6–7, and rows 8–9. Row 1 supplies the previous price but belongs to no match. The result timestamps are 2, 3, 5; 6, 6, 7; and 8, 8, 9.](diagrams/quickstart-matches.svg)

Each bracket covers one selected match. A single falling row can supply both
`start_ts` and `bottom_ts`, as it does in matches 2 and 3.

The final `ORDER BY` sorts completed result rows. It is separate from the
ordering inside `MATCH_RECOGNIZE`, which determines how input rows are matched.

## Continue with your application

[Application integration](integration.md) shows the dependency pins and session
setup for an existing DataFusion application. [Writing row patterns](sql/README.md)
develops the query model, including competing matches, overlap, and aggregates.
The [SQL reference](sql/reference.md) records exact syntax, defaults, and
limitations.
