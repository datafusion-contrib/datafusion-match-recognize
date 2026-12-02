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

use std::fs;

use datafusion::arrow::error::ArrowError;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::DataFusionError;
use datafusion::parquet::{
    arrow::arrow_writer::ArrowWriter, file::properties::WriterProperties,
};
use tpchgen::generators::{
    CustomerGenerator, LineItemGenerator, NationGenerator, OrderGenerator, PartGenerator,
    PartSuppGenerator, RegionGenerator, SupplierGenerator,
};
use tpchgen_arrow::{
    CustomerArrow, LineItemArrow, NationArrow, OrderArrow, PartArrow, PartSuppArrow,
    RegionArrow, SupplierArrow,
};

use crate::tpc_data::{self, TpcDataset};

pub const TPCH_TABLE_NAMES: &[&str] = &[
    "region", "nation", "customer", "supplier", "part", "partsupp", "orders", "lineitem",
];

// tpchgen truncates 10,000 * scale to a supplier count. The part-supplier
// generator requires at least one supplier.
const MIN_SCALE_FACTOR: f64 = 0.0001;

/// Ensure workspace-relative TPCH data exists for the given scale factor.
pub fn ensure_tpch_data(scale_factor: f64) -> datafusion::common::Result<()> {
    let base_dir = tpc_data::shared_data_root().join(TpcDataset::Tpch.dir_name());
    let data_dir = tpc_data::scale_data_path(&base_dir, scale_factor);

    let needs_generation = !tpc_data::generated_tables_exist(&data_dir, TPCH_TABLE_NAMES);

    if needs_generation {
        eprintln!("[tpch] begin generation (sf={scale_factor}) -> {data_dir:?}");
        eprintln!("[tpch] this is a one-time setup and may take a few seconds...");

        generate_tpch_data(&base_dir, scale_factor)?;

        log::info!("[tpch] generation complete");
    } else {
        log::info!("[tpch] reusing existing data at {data_dir:?}");
    }

    Ok(())
}

// generate_table creates a parquet file in the data directory from an arrow RecordBatch row
// source. The tpchgen generators produce data that is already sorted by primary key columns.
fn generate_table<A>(
    mut data_source: A,
    table_name: &str,
    data_dir: &std::path::Path,
) -> datafusion::common::Result<()>
where
    A: Iterator<Item = Result<RecordBatch, ArrowError>>,
{
    let output_path = data_dir.join(format!("{table_name}.parquet"));

    if let Some(first_batch) = data_source.next() {
        let first_batch = first_batch?;
        let mut file = tempfile::NamedTempFile::new_in(data_dir)?;
        let props = WriterProperties::builder().build();
        let mut writer =
            ArrowWriter::try_new(file.as_file_mut(), first_batch.schema(), Some(props))?;

        writer.write(&first_batch)?;

        for batch in data_source {
            writer.write(&batch?)?;
        }

        writer.close()?;
        // Cache hits must see a complete Parquet footer; failures preserve any old table.
        file.persist(&output_path)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
    }

    Ok(())
}

/// Generate every TPC-H table under the scale-specific `{base_dir}/sf_<scale>`
/// directory.
pub fn generate_tpch_data(
    base_dir: &std::path::Path,
    sf: f64,
) -> datafusion::common::Result<()> {
    if !sf.is_finite() || sf < MIN_SCALE_FACTOR {
        return Err(DataFusionError::Plan(format!(
            "local TPC-H generation requires a finite scale factor of at least {MIN_SCALE_FACTOR}, got {sf}"
        )));
    }
    let data_dir = tpc_data::scale_data_path(base_dir, sf);
    fs::create_dir_all(&data_dir).map_err(|error| {
        DataFusionError::from(error).context(format!(
            "Creating TPC-H data directory {}",
            data_dir.display()
        ))
    })?;

    macro_rules! must_generate_tpch_table {
        ($generator:ident, $arrow:ident, $name:literal) => {
            let table_name = $name;
            eprintln!("[tpch] generating {table_name} (sf={sf}) -> {:?}", data_dir);
            generate_table(
                // Generate data in a single partition with batch size of 8192
                $arrow::new($generator::new(sf, 1, 1)).with_batch_size(8192),
                $name,
                &data_dir,
            )
            .map_err(|error| {
                error.context(format!(
                    "Generating TPC-H table {table_name} in {}",
                    data_dir.display()
                ))
            })?;
            eprintln!("[tpch] finished {table_name}");
        };
    }

    must_generate_tpch_table!(RegionGenerator, RegionArrow, "region");
    must_generate_tpch_table!(NationGenerator, NationArrow, "nation");
    must_generate_tpch_table!(CustomerGenerator, CustomerArrow, "customer");
    must_generate_tpch_table!(SupplierGenerator, SupplierArrow, "supplier");
    must_generate_tpch_table!(PartGenerator, PartArrow, "part");
    must_generate_tpch_table!(PartSuppGenerator, PartSuppArrow, "partsupp");
    must_generate_tpch_table!(OrderGenerator, OrderArrow, "orders");
    must_generate_tpch_table!(LineItemGenerator, LineItemArrow, "lineitem");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int32Array};
    use datafusion::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use super::*;

    #[test]
    fn generation_requires_at_least_one_supplier_before_creating_files() {
        let base = tempfile::tempdir().unwrap();
        let error = generate_tpch_data(base.path(), 0.00005).unwrap_err();
        assert!(error.to_string().contains("at least 0.0001"), "{error}");
        assert_eq!(fs::read_dir(base.path()).unwrap().count(), 0);

        generate_tpch_data(base.path(), MIN_SCALE_FACTOR).unwrap();
        let data = tpc_data::scale_data_path(base.path(), MIN_SCALE_FACTOR);
        assert!(tpc_data::generated_tables_exist(&data, TPCH_TABLE_NAMES));
    }

    #[test]
    fn generation_returns_directory_errors_with_path_context() {
        let obstruction = tempfile::NamedTempFile::new().unwrap();
        let error = generate_tpch_data(obstruction.path(), 0.01).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("Creating TPC-H data directory"),
            "{message}"
        );
        assert!(
            message.contains(&obstruction.path().display().to_string()),
            "{message}"
        );
    }

    #[test]
    fn table_publication_preserves_absent_or_existing_target_on_batch_error()
    -> Result<(), Box<dyn std::error::Error>> {
        let directory = tempfile::tempdir()?;
        let output_path = directory.path().join("tiny.parquet");
        let batch = RecordBatch::try_from_iter([(
            "value",
            Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
        )])?;

        for existing in [false, true] {
            if existing {
                generate_table(
                    std::iter::once(Ok(batch.slice(0, 1))),
                    "tiny",
                    directory.path(),
                )?;
            }
            let previous = fs::read(&output_path).ok();
            let error = generate_table(
                [
                    Ok(batch.clone()),
                    Err(ArrowError::ParseError("injected second batch".into())),
                ]
                .into_iter(),
                "tiny",
                directory.path(),
            )
            .unwrap_err();
            assert!(error.to_string().contains("injected second batch"));
            assert_eq!(fs::read(&output_path).ok(), previous);
        }

        generate_table(std::iter::once(Ok(batch.clone())), "tiny", directory.path())?;
        let file = fs::File::open(output_path)?;
        let batches = ParquetRecordBatchReaderBuilder::try_new(file)?
            .build()?
            .collect::<Result<Vec<_>, ArrowError>>()?;
        assert_eq!(batches, vec![batch]);
        Ok(())
    }
}
