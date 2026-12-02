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

use std::path::Path;
use std::time::Duration;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::CsvReadOptions;
use datafusion_match_recognize::new_match_recognize_context;
use futures::TryStreamExt;

#[tokio::main]
async fn main() -> Result<()> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_limit(64 * 1024 * 1024, 1.0)
        .build_arc()?;
    let builder = SessionStateBuilder::new()
        .with_default_features()
        .with_runtime_env(runtime);
    let ctx = new_match_recognize_context(builder)?;

    let csv_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/temperature_events.csv");
    let csv_path = csv_path.to_string_lossy().into_owned();

    let schema = Schema::new(vec![
        Field::new("machine_id", DataType::Utf8, false),
        Field::new("ts", DataType::Int32, false),
        Field::new("temperature_c", DataType::Int32, false),
    ]);

    ctx.register_csv(
        "temperature_events",
        csv_path.as_str(),
        CsvReadOptions::new().schema(&schema).has_header(true),
    )
    .await?;

    let query = r#"
        SELECT
            machine_id,
            first_ts,
            last_ts,
            min_temperature_c,
            breach_count,
            match_no
        FROM temperature_events
        MATCH_RECOGNIZE (
            PARTITION BY machine_id
            ORDER BY ts
            MEASURES
                FIRST(COLD.ts) AS first_ts,
                LAST(COLD.ts) AS last_ts,
                MIN(COLD.temperature_c) AS min_temperature_c,
                COUNT(COLD.*) AS breach_count,
                MATCH_NUMBER() AS match_no
            ONE ROW PER MATCH
            AFTER MATCH SKIP PAST LAST ROW
            PATTERN (COLD{2,})
            DEFINE
                COLD AS temperature_c < 0
        )
        ORDER BY machine_id, match_no
    "#;

    let expected = [
        ["boiler-1", "2", "3", "-3", "2", "1"],
        ["boiler-1", "5", "7", "-6", "3", "2"],
        ["compressor-2", "4", "6", "-5", "3", "1"],
    ];
    let mut expected_rows = expected.iter();
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut stream = ctx.sql(query).await?.execute_stream().await?;
        while let Some(batch) = stream.try_next().await? {
            assert_eq!(batch.num_columns(), 6);
            for row in 0..batch.num_rows() {
                let expected_row = expected_rows.next().expect("unexpected result row");
                for (column, expected_value) in batch.columns().iter().zip(expected_row) {
                    assert_eq!(array_value_to_string(column, row)?, *expected_value);
                }
            }
            println!("{}", pretty_format_batches(&[batch])?);
        }
        assert!(expected_rows.next().is_none(), "missing result rows");
        Ok::<_, DataFusionError>(())
    })
    .await
    .map_err(|_| DataFusionError::Execution("query exceeded 30 seconds".into()))??;

    Ok(())
}
