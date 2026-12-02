# Query recipes

These patterns are starting points rather than portable business rules. Give
each partition a unique order, choose thresholds in the units of the ordering
and value columns, and test the resulting match boundaries on representative
data.

## Group reconnected calls into sessions

Assume `call_events(caller, callee, second_num)`, with unique `second_num`
values inside each caller/callee pair. This query returns sessions that contain
an initial call and at least one reconnect less than 60 seconds after the
preceding call:

```sql
SELECT caller, callee, session_no, start_ts, end_ts, restart_count
FROM call_events
MATCH_RECOGNIZE (
    PARTITION BY caller, callee
    ORDER BY second_num
    MEASURES
        MATCH_NUMBER() AS session_no,
        FIRST(CALL.second_num) AS start_ts,
        LAST(second_num) AS end_ts,
        COUNT(RESTART.*) AS restart_count
    ONE ROW PER MATCH
    PATTERN (CALL RESTART+)
    DEFINE
        CALL AS TRUE,
        RESTART AS second_num - PREV(second_num) < 60
)
ORDER BY caller, callee, session_no;
```

`RESTART+` requires at least one reconnect. Change it to `RESTART*` when a
one-call session is meaningful. The strict comparison treats a gap of exactly
60 seconds as the start of a new session.

See [find small transfers followed by a large transfer](#find-small-transfers-followed-by-a-large-transfer)
below for an example using a candidate-anchored `LAST(SMALL.day_num)` condition
in `DEFINE`.

## Detect consecutive alert breaches

Assume `temperature_events(machine_id, ts, temperature)`, ordered uniquely by
`ts` within each machine. This query emits an alert for every run of at least
two readings below zero:

```sql
SELECT machine_id, first_ts, last_ts, breach_count
FROM temperature_events
MATCH_RECOGNIZE (
    PARTITION BY machine_id
    ORDER BY ts
    MEASURES
        FIRST(COLD.ts) AS first_ts,
        LAST(COLD.ts) AS last_ts,
        COUNT(COLD.*) AS breach_count
    ONE ROW PER MATCH
    PATTERN (COLD{2,})
    DEFINE
        COLD AS temperature < 0
)
ORDER BY machine_id, first_ts;
```

A reading at or above zero ends the current run. For readings
`3, -1, 1, -2, -5, -1, 2` at timestamps 1–7, the isolated negative reading at
`ts = 2` produces no alert; the three consecutive negative readings at
timestamps 4–6 produce one result (`first_ts = 4`, `last_ts = 6`,
`breach_count = 3`).

![For compressor-2, temperatures 3, -1, 1, -2, -5, -1, and 2 at timestamps 1 through 7 produce one alert: first_ts 4, last_ts 6, breach_count 3. The isolated negative reading at timestamp 2 is too short.](../diagrams/temperature-alerts.svg)

The checked
[`temperature_alerts_csv.rs`](../../match-recognize/examples/temperature_alerts_csv.rs)
application runs this shape against CSV input with bounded memory and streamed
output.

## Find small transfers followed by a large transfer

Assume `transfer_events(user_id, day_num, amount)`, with `day_num` unique within
each user. The next pattern requires at least three consecutive small transfers
and then a large transfer less than ten days after the final small transfer:

```sql
SELECT user_id, first_small_day, large_day, large_amount
FROM transfer_events
MATCH_RECOGNIZE (
    PARTITION BY user_id
    ORDER BY day_num
    MEASURES
        FIRST(SMALL.day_num) AS first_small_day,
        LARGE.day_num AS large_day,
        LARGE.amount AS large_amount
    ONE ROW PER MATCH
    PATTERN (SMALL{3,} LARGE)
    DEFINE
        SMALL AS amount < 2000,
        LARGE AS amount >= 1000000
            AND LARGE.day_num - LAST(SMALL.day_num) < 10
)
ORDER BY user_id;
```

The delay applies between `LARGE` and the last `SMALL`; it does not limit the
duration of the complete sequence. A row that satisfies neither role interrupts
the pattern. Adapt the amount thresholds, repetition bound, and delay together
with the application's treatment of intervening rows.

The repository's
[`examples_recipes.slt`](../../match-recognize-testing-e2e/test_files/execution/synthetic/smoke/examples_recipes.slt)
and
[`examples_recipes__match_aware.slt`](../../match-recognize-testing-e2e/test_files/execution/synthetic/smoke/examples_recipes__match_aware.slt)
suites verify these queries against concrete inputs and complete expected
results.
