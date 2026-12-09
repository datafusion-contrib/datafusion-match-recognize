# Runnable Application Examples

These examples show supported application-facing use of
`datafusion-match-recognize`. Each prints its result and checks every
expected row.

| Example | Input and purpose | Run |
| --- | --- | --- |
| [`quickstart.rs`](quickstart.rs) | In-memory Arrow data and the normal session installer | `cargo run -p datafusion-match-recognize --example quickstart` |
| [`incident_escalation.rs`](incident_escalation.rs) | Multi-stage SRE alert storm and incident escalation using `PREV`, 3-arg `NEXT`, `FIRST`/`LAST`, self-referencing running `MIN`/`MAX` plus `AVG`/`SUM` in `DEFINE`, reluctant `OK*?`, and `CLASSIFIER()` | `cargo run -p datafusion-match-recognize --example incident_escalation` |
| [`temperature_alerts_csv.rs`](temperature_alerts_csv.rs) | CSV alerts, a bounded memory pool, streamed results, and a query timeout | `cargo run -p datafusion-match-recognize --example temperature_alerts_csv` |
| [`running_count.rs`](running_count.rs) | `COUNT` in `DEFINE` limits each selected match to two rows | `cargo run -p datafusion-match-recognize --example running_count` |

All four examples run with the default `sql` feature enabled.

Both `quickstart.rs` and `running_count.rs` are copied into and run in the
standalone external-adopter smoke project (and packaged-example checks), so keep
both self-contained without fixture files or workspace dev-dependencies, and
update the [application integration guide](../../docs/integration.md) in the
same change when `quickstart.rs` setup changes.
