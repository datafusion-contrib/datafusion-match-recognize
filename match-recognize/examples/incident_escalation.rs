// Licensed under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// This product includes software developed at Datadog (https://www.datadoghq.com/) Copyright 2025-Present Datadog, Inc.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::error::Result;
use datafusion::execution::SessionStateBuilder;
use datafusion_match_recognize::new_match_recognize_context;

#[tokio::main]
async fn main() -> Result<()> {
    let builder = SessionStateBuilder::new().with_default_features();
    let ctx = new_match_recognize_context(builder)?;

    ctx.register_batch("service_metrics", service_metrics_batch()?)?;

    let batches = ctx.sql(INCIDENT_QUERY).await?.collect().await?;
    let formatted = pretty_format_batches(&batches)?.to_string();
    println!("{formatted}");

    assert_eq!(formatted, EXPECTED_ROWS.join("\n"));
    Ok(())
}

const INCIDENT_QUERY: &str = r#"
        SELECT
            service,
            incident_no,
            started_at,
            escalated_at,
            degraded_mins,
            storm_errors,
            min_degraded_ms,
            max_degraded_ms,
            escalation,
            final_latency_ms
        FROM service_metrics
        MATCH_RECOGNIZE (
            PARTITION BY service
            ORDER BY ts_min
            MEASURES
                MATCH_NUMBER()           AS incident_no,
                FIRST(SPIKE.ts_min)      AS started_at,
                LAST(ts_min)             AS escalated_at,
                COUNT(DEGRADED.*)        AS degraded_mins,
                SUM(DEGRADED.errors)     AS storm_errors,
                MIN(DEGRADED.latency_ms) AS min_degraded_ms,
                MAX(DEGRADED.latency_ms) AS max_degraded_ms,
                CLASSIFIER()             AS escalation,
                LAST(latency_ms)         AS final_latency_ms
            ONE ROW PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (SPIKE (OK*? DEGRADED){2,} OK*? (OUTAGE | PAGE))
            DEFINE
                SPIKE    AS latency_ms >= 2 * PREV(latency_ms)
                            AND latency_ms >= 250,
                OK       AS status = 'ok' AND errors < 10 AND latency_ms < 300,
                DEGRADED AS status <> 'down'
                            AND (errors >= 10 OR latency_ms >= 300)
                            AND ts_min - FIRST(SPIKE.ts_min) <= 15
                            AND latency_ms >= 0.8 * MAX(DEGRADED.latency_ms)
                            AND MIN(DEGRADED.latency_ms) >= FIRST(SPIKE.latency_ms),
                OUTAGE   AS status = 'down'
                            AND NEXT(status, 1, 'down') = 'down'
                            AND ts_min - LAST(DEGRADED.ts_min) <= 5,
                PAGE     AS errors >= 50
                            AND latency_ms > MAX(DEGRADED.latency_ms)
                            AND latency_ms >= 1.5 * AVG(DEGRADED.latency_ms)
                            AND SUM(DEGRADED.errors) >= 50
                            AND ts_min - LAST(DEGRADED.ts_min) <= 5
        )
        ORDER BY service, incident_no
    "#;

const EXPECTED_ROWS: &[&str] = &[
    "+--------------+-------------+------------+--------------+---------------+--------------+-----------------+-----------------+------------+------------------+",
    "| service      | incident_no | started_at | escalated_at | degraded_mins | storm_errors | min_degraded_ms | max_degraded_ms | escalation | final_latency_ms |",
    "+--------------+-------------+------------+--------------+---------------+--------------+-----------------+-----------------+------------+------------------+",
    "| checkout-api | 1           | 2          | 7            | 3             | 75           | 340             | 440             | PAGE       | 680              |",
    "| payments-api | 1           | 2          | 5            | 2             | 37           | 310             | 380             | OUTAGE     | 950              |",
    "+--------------+-------------+------------+--------------+---------------+--------------+-----------------+-----------------+------------+------------------+",
];

fn service_metrics_batch() -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("service", DataType::Utf8, false),
        Field::new("ts_min", DataType::Int64, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("latency_ms", DataType::Int64, false),
        Field::new("errors", DataType::Int64, false),
    ]));

    // Three services:
    // - checkout-api: spike (280 ms), degraded storm with a brief healthy flicker at
    //   minute 4 (min 340 >= 280, each minute >= 0.8 * running max), then PAGE at
    //   minute 7 (680 > max 440 and >= 1.5 * avg 400).
    // - payments-api: spike (260 ms), two degraded minutes, then a sustained OUTAGE at
    //   minute 5 confirmed by minute 6 via NEXT(status, 1, 'down').
    // - search-api: spike (290 ms), degraded minute (450 ms) that drops below 0.8 * max
    //   (310 ms), then a single-minute down flap (next='ok') -> no incident.
    let rows = [
        ("checkout-api", 1, "ok", 110, 1),
        ("checkout-api", 2, "ok", 280, 4),
        ("checkout-api", 3, "warn", 340, 18),
        ("checkout-api", 4, "ok", 190, 2),
        ("checkout-api", 5, "warn", 420, 25),
        ("checkout-api", 6, "warn", 440, 32),
        ("checkout-api", 7, "err", 680, 65),
        ("checkout-api", 8, "ok", 130, 0),
        ("payments-api", 1, "ok", 90, 0),
        ("payments-api", 2, "warn", 260, 6),
        ("payments-api", 3, "warn", 310, 15),
        ("payments-api", 4, "warn", 380, 22),
        ("payments-api", 5, "down", 950, 90),
        ("payments-api", 6, "down", 980, 95),
        ("search-api", 1, "ok", 100, 0),
        ("search-api", 2, "warn", 290, 3),
        ("search-api", 3, "warn", 450, 15),
        ("search-api", 4, "warn", 310, 12),
        ("search-api", 5, "down", 500, 40),
        ("search-api", 6, "ok", 115, 0),
    ];

    let services: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let ts_mins: Vec<i64> = rows.iter().map(|r| r.1).collect();
    let statuses: Vec<&str> = rows.iter().map(|r| r.2).collect();
    let latencies: Vec<i64> = rows.iter().map(|r| r.3).collect();
    let errors: Vec<i64> = rows.iter().map(|r| r.4).collect();

    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(services)),
        Arc::new(Int64Array::from(ts_mins)),
        Arc::new(StringArray::from(statuses)),
        Arc::new(Int64Array::from(latencies)),
        Arc::new(Int64Array::from(errors)),
    ];

    Ok(RecordBatch::try_new(schema, columns)?)
}

#[cfg(all(test, feature = "substrait"))]
mod tests {
    use super::*;
    use datafusion::datasource::MemTable;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::SessionConfig;
    use datafusion_match_recognize::substrait::{
        from_substrait_plan_with_match_recognize, to_substrait_plan_with_match_recognize,
    };

    #[tokio::test]
    async fn incident_rows_and_plan_across_batches_and_substrait() -> Result<()> {
        let data = service_metrics_batch()?;
        for batch_size in [1, 2, 3, 7, 8192] {
            let config = SessionConfig::new()
                .with_batch_size(batch_size)
                .with_target_partitions(4);
            let builder = SessionStateBuilder::new()
                .with_config(config)
                .with_default_features();
            let ctx = new_match_recognize_context(builder)?;
            let chunks = (0..data.num_rows())
                .step_by(batch_size)
                .map(|offset| {
                    data.slice(offset, batch_size.min(data.num_rows() - offset))
                })
                .collect();
            ctx.register_table(
                "service_metrics",
                Arc::new(MemTable::try_new(data.schema(), vec![chunks])?),
            )?;

            let state = ctx.state();
            let native = ctx.sql(INCIDENT_QUERY).await?.into_unoptimized_plan();
            let wire = to_substrait_plan_with_match_recognize(&native, &state)?;
            let imported =
                from_substrait_plan_with_match_recognize(&state, &wire).await?;
            for (source, logical) in [("SQL", native), ("Substrait", imported)] {
                let physical = state.create_physical_plan(&logical).await?;
                let plan = displayable(physical.as_ref()).indent(false).to_string();
                let (downstream, matcher_and_input) =
                    plan.split_once("MatchRecognizePatternExec").unwrap();
                assert!(
                    !downstream.contains("AggregateExec")
                        && !downstream.contains("RepartitionExec"),
                    "{source}, batch size {batch_size}: {plan}"
                );
                assert!(
                    matcher_and_input.contains("HashGroupedOrderExec")
                        && !matcher_and_input.contains("BoundedWindowAggExec")
                        && !matcher_and_input.contains("SortExec"),
                    "{source}, batch size {batch_size}: {plan}"
                );
                for summary in [
                    "LAST(CLASSIFIER()):DirectEdge",
                    "MIN(DEGRADED.latency_ms):DirectRegister",
                    "MAX(DEGRADED.latency_ms):DirectRegister",
                    "SUM(DEGRADED.errors):DirectRegister",
                ] {
                    assert!(
                        matcher_and_input.contains(summary),
                        "{source}, batch size {batch_size}: missing {summary} in {plan}"
                    );
                }
                let rows = collect(physical, ctx.task_ctx()).await?;
                assert_eq!(
                    pretty_format_batches(&rows)?.to_string(),
                    EXPECTED_ROWS.join("\n"),
                    "{source}, batch size {batch_size}"
                );
            }
        }
        Ok(())
    }
}
