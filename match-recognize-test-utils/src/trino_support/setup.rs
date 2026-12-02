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

//! Creates Trino memory schemas and fills them with test data.
//!

use crate::tpc_data::TpcDataset;
use crate::tpcds_tables::{
    TPCDS_TABLE_NAMES, get_tpcds_table_schema, tpcds_schema_name_for_scale,
};
use crate::tpch_tables::{
    TEST_TPCH_TABLE_SPECS, TestTpchTableSpec, tpch_schema_name_for_scale,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DataFusionError, Result};

use super::client::{execute_trino_statement, http_client_default};

/// Quote one Trino SQL identifier, including reserved words and embedded quotes.
pub fn quote_trino_identifier(identifier: &str) -> String {
    format!("\"{}\"", identifier.replace('"', "\"\""))
}

/// Create or reuse a memory-catalog schema and verify that it can be selected
/// with `USE`. The supplied schema name is a raw identifier, quoted in SQL.
async fn setup_trino_schema(base_url: &str, schema_name: &str) -> Result<()> {
    let client = http_client_default()?;

    let schema_identifier = quote_trino_identifier(schema_name);
    let setup_sqls = vec![
        format!("CREATE SCHEMA IF NOT EXISTS memory.{schema_identifier}"),
        format!("USE memory.{schema_identifier}"),
    ];

    for sql in setup_sqls {
        execute_trino_statement(&client, base_url, &sql, schema_name).await?;
    }

    Ok(())
}

async fn setup_trino_table(
    client: &reqwest::Client,
    base_url: &str,
    schema: &str,
    source_schema: &str,
    table_name: &str,
    projection: &str,
) -> Result<()> {
    execute_trino_statement(
        client,
        base_url,
        &format!("DROP TABLE IF EXISTS {table_name}"),
        schema,
    )
    .await?;

    let create_table_sql = format!(
        "CREATE TABLE IF NOT EXISTS {table_name} AS SELECT {projection} FROM {source_schema}.{table_name}"
    );
    execute_trino_statement(client, base_url, &create_table_sql, schema).await?;
    Ok(())
}

async fn setup_trino_tpch_table_from_spec(
    client: &reqwest::Client,
    base_url: &str,
    schema: &str,
    tpch_schema: &str,
    spec: &TestTpchTableSpec,
) -> Result<()> {
    setup_trino_table(
        client,
        base_url,
        schema,
        tpch_schema,
        spec.name,
        spec.trino_projection,
    )
    .await
}

/// Replace the repository's TPC-H test tables in a memory schema.
///
/// The source is `tpch.tiny` for scale `0.01`, `tpch.sfN` for integer scales,
/// or a quoted fractional schema such as `tpch."sf0.1"`. Table names and
/// projections come from [`TEST_TPCH_TABLE_SPECS`].
async fn setup_trino_tpch_tables(
    base_url: &str,
    schema_name: &str,
    scale_factor: f64,
) -> Result<()> {
    let client = http_client_default()?;
    setup_trino_schema(base_url, schema_name).await?;

    let tpch_schema = tpch_schema_name_for_scale(scale_factor)?;

    for (i, spec) in TEST_TPCH_TABLE_SPECS.iter().enumerate() {
        eprint!(
            "  Creating table {} ({}/{})...",
            spec.name,
            i + 1,
            TEST_TPCH_TABLE_SPECS.len()
        );
        setup_trino_tpch_table_from_spec(
            &client,
            base_url,
            schema_name,
            &tpch_schema,
            spec,
        )
        .await?;
        eprintln!(" ✓");
    }

    Ok(())
}

/// Replace all repository TPC-DS test tables in a memory schema.
///
/// The source is `tpcds.tiny` for scale `0.01` or a supported integer
/// `tpcds.sfN` schema. Names come from [`TPCDS_TABLE_NAMES`]; identifier widths
/// follow the canonical schema used for generated DataFusion data.
async fn setup_trino_tpcds_tables(
    base_url: &str,
    schema_name: &str,
    scale_factor: f64,
) -> Result<()> {
    let client = http_client_default()?;
    setup_trino_schema(base_url, schema_name).await?;

    let tpcds_schema = tpcds_schema_name_for_scale(scale_factor)?;

    for (i, &name) in TPCDS_TABLE_NAMES.iter().enumerate() {
        eprint!(
            "  Creating table {} ({}/{})...",
            name,
            i + 1,
            TPCDS_TABLE_NAMES.len()
        );
        setup_trino_table(
            &client,
            base_url,
            schema_name,
            &tpcds_schema,
            name,
            &tpcds_projection(name),
        )
        .await?;
        eprintln!(" ✓");
    }

    Ok(())
}

/// Analyze each canonical TPC-DS import projection against the pinned Trino.
///
/// The `tiny` connector supplies metadata only: `LIMIT 0` avoids generating
/// rows, creating memory tables, or loading the full benchmark dataset.
pub async fn check_trino_tpcds_projections(base_url: &str) -> Result<()> {
    let client = http_client_default()?;
    for &table in TPCDS_TABLE_NAMES {
        let sql = format!(
            "SELECT {} FROM tpcds.tiny.{} LIMIT 0",
            tpcds_projection(table),
            quote_trino_identifier(table)
        );
        execute_trino_statement(&client, base_url, &sql, "default")
            .await
            .map_err(|error| {
                DataFusionError::Context(
                    format!("TPC-DS import projection for {table}"),
                    Box::new(error),
                )
            })?;
    }
    eprintln!(
        "Verified {} TPC-DS import projections without loading rows.",
        TPCDS_TABLE_NAMES.len()
    );
    Ok(())
}

fn tpcds_projection(table: &str) -> String {
    // Trino 484 narrows identifiers at small scales; keep our generated data's
    // canonical BIGINT widths for both query results and benchmark inputs.
    get_tpcds_table_schema(table)
        .fields()
        .iter()
        .map(|field| {
            let name = field.name().as_str();
            // The connector retains this truncated spelling from its generator.
            let source_name = match (table, name) {
                ("promotion", "p_response_target") => "p_response_targe",
                _ => name,
            };
            let source = quote_trino_identifier(source_name);
            if field.data_type() == &DataType::Int64 {
                format!(
                    "CAST({source} AS BIGINT) AS {}",
                    quote_trino_identifier(name)
                )
            } else if source_name != name {
                format!("{source} AS {}", quote_trino_identifier(name))
            } else {
                source
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Replace the selected repository TPC-derived table set in a memory schema.
pub async fn setup_trino_dataset_tables(
    dataset: TpcDataset,
    base_url: &str,
    schema_name: &str,
    scale_factor: f64,
) -> Result<()> {
    match dataset {
        TpcDataset::Tpch => {
            setup_trino_tpch_tables(base_url, schema_name, scale_factor).await
        }
        TpcDataset::Tpcds => {
            setup_trino_tpcds_tables(base_url, schema_name, scale_factor).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Int64Array;
    use datafusion::prelude::SessionContext;

    #[tokio::test]
    async fn tpcds_projection_normalizes_identifier_widths_and_column_names() {
        let context = SessionContext::new();
        let sql = format!(
            "SELECT {} FROM (VALUES \
             (CAST(7 AS INTEGER), CAST(NULL AS INTEGER), CAST(100 AS INTEGER)), \
             (CAST(8 AS INTEGER), CAST(5 AS INTEGER), CAST(NULL AS INTEGER))) \
             source(ib_income_band_sk, ib_lower_bound, ib_upper_bound)",
            tpcds_projection("income_band")
        );
        let frame = context.sql(&sql).await.unwrap();
        assert_eq!(
            frame.schema().as_arrow(),
            &get_tpcds_table_schema("income_band")
        );
        let batches = frame.collect().await.unwrap();
        let batch = &batches[0];
        let identifiers = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(identifiers.values().as_ref(), &[7, 8]);
        assert!(batch.column(1).is_null(0));
        assert!(batch.column(2).is_null(1));

        let promotion_projection = tpcds_projection("promotion");
        let response_target = promotion_projection
            .split(", ")
            .find(|column| column.ends_with(" AS \"p_response_target\""))
            .unwrap();
        let frame = context
            .sql(&format!(
                "SELECT {response_target} FROM (VALUES (42)) source(p_response_targe)"
            ))
            .await
            .unwrap();
        assert_eq!(frame.schema().field(0).name(), "p_response_target");
        frame.collect().await.unwrap();
    }
}
