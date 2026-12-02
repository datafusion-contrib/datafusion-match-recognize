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

//! Local TPC-DS-derived data generation for tests.
//!
//! This module embeds the Rust `tpcdsgen` generator from `tpcgen-rs`, writes
//! Trino-compatible data as UTF-8 pipe-delimited `.dat` files, and converts it
//! to Parquet with the workspace DataFusion version.

use std::fmt::Write as _;
use std::fs;
use std::fs::File;
use std::future::Future;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::{DataFusionError, Result};
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::prelude::{CsvReadOptions, SessionConfig, SessionContext};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::runtime::{Builder, Handle, RuntimeFlavor};
use tpcdsgen::config::{CompatMode, Session, Table};
use tpcdsgen::row::*;

use crate::tpc_data::{self, TpcDataset};
use crate::tpcds_tables::{
    TPCDS_TABLE_NAMES, get_tpcds_table_schema, validate_tpcds_scale,
};

const CACHE_MARKER: &str = "generation.json";
const JAVA_REFERENCE: &str = "694fe76431486c3352749cd94bb29f5e9d50987f";
// Increment when text normalization, NULL parsing, or conversion semantics change.
const CONVERSION_VERSION: u32 = 2;

fn compatibility_mode(scale_factor: f64) -> CompatMode {
    // For our supported scales, these upstream modes match Trino 1.7's reason
    // domain: one row at SF0.01; 75 corrected descriptions at integer scales.
    // C keeps all 75 rows below SF1, so tiny data must use the legacy Trino mode.
    if scale_factor == 0.01 {
        CompatMode::Trino
    } else {
        CompatMode::C
    }
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheProvenance {
    generator_revision: String,
    compatibility_mode: String,
    java_reference: String,
    scale: String,
    schema_sha256: String,
    conversion_version: u32,
}

impl CacheProvenance {
    fn current(scale_factor: f64) -> Result<Self> {
        validate_tpcds_scale(scale_factor)?;
        // The pinned dependency stays on one manifest line. Read its revision
        // directly so changing the pin cannot silently reuse an older cache.
        let generator_revision = include_str!("../Cargo.toml")
            .lines()
            .find(|line| line.starts_with("tpcdsgen = "))
            .and_then(|line| line.split("rev = \"").nth(1))
            .and_then(|revision| revision.split('"').next())
            .filter(|revision| {
                revision.len() == 40
                    && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
            .ok_or_else(|| {
                DataFusionError::Internal(
                    "TPC-DS generator requires a full manifest revision".into(),
                )
            })?;
        Ok(Self {
            generator_revision: generator_revision.into(),
            compatibility_mode: format!("{:?}", compatibility_mode(scale_factor)),
            java_reference: JAVA_REFERENCE.into(),
            scale: scale_factor.to_string(),
            schema_sha256: schema_fingerprint(
                TPCDS_TABLE_NAMES
                    .iter()
                    .map(|&table| (table, get_tpcds_table_schema(table))),
            )?,
            conversion_version: CONVERSION_VERSION,
        })
    }

    fn digest(&self) -> Result<String> {
        let bytes = serde_json::to_vec(self)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        let hash = sha256_hex(&bytes);
        Ok(hash[..16].to_string())
    }

    fn data_dir(&self, base_dir: &Path, scale_factor: f64) -> Result<PathBuf> {
        let digest = self.digest()?;
        Ok(tpc_data::scale_data_path(base_dir, scale_factor)
            .join(format!("gen_{digest}")))
    }
}

pub(crate) fn provenance_data_dir(base_dir: &Path, scale_factor: f64) -> Result<PathBuf> {
    CacheProvenance::current(scale_factor)?.data_dir(base_dir, scale_factor)
}

fn schema_fingerprint<'a>(
    tables: impl IntoIterator<Item = (&'a str, Schema)>,
) -> Result<String> {
    let schemas = tables
        .into_iter()
        .map(|(name, schema)| {
            let fields = schema
                .fields()
                .iter()
                .map(|field| {
                    (
                        field.name().clone(),
                        field.data_type().to_string(),
                        field.is_nullable(),
                    )
                })
                .collect::<Vec<_>>();
            (name, fields)
        })
        .collect::<Vec<_>>();
    let bytes = serde_json::to_vec(&schemas)
        .map_err(|error| DataFusionError::External(Box::new(error)))?;
    Ok(sha256_hex(&bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(hex, "{byte:02x}").expect("writing to a String succeeds");
    }
    hex
}

fn cache_matches(data_dir: &Path, expected: &CacheProvenance) -> Result<bool> {
    let bytes = match fs::read(data_dir.join(CACHE_MARKER)) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(io_error(error)),
    };
    let Ok(actual) = serde_json::from_slice::<CacheProvenance>(&bytes) else {
        return Ok(false);
    };
    if actual != *expected {
        return Ok(false);
    }
    for table in TPCDS_TABLE_NAMES {
        if !has_nonempty_parquet(&data_dir.join(format!("{table}.parquet")))? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn has_nonempty_parquet(table_root: &Path) -> Result<bool> {
    let metadata = match fs::metadata(table_root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(io_error(error)),
    };
    if metadata.is_file() {
        return Ok(metadata.len() > 0);
    }
    if metadata.is_dir() {
        for entry in fs::read_dir(table_root).map_err(io_error)? {
            let entry = entry.map_err(io_error)?;
            if entry.path().extension().is_some_and(|ext| ext == "parquet") {
                let metadata = entry.metadata().map_err(io_error)?;
                if metadata.is_file() && metadata.len() > 0 {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

fn write_cache_marker(data_dir: &Path, provenance: &CacheProvenance) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(provenance)
        .map_err(|error| DataFusionError::External(Box::new(error)))?;
    fs::write(data_dir.join(CACHE_MARKER), bytes).map_err(io_error)
}

/// Ensure workspace-relative TPC-DS-derived Parquet data exists.
pub fn ensure_tpcds_data(scale_factor: f64) -> Result<()> {
    let base_dir = tpc_data::shared_data_root().join(TpcDataset::Tpcds.dir_name());
    ensure_tpcds_data_in(&base_dir, scale_factor)
}

/// Ensure all TPC-DS tables exist beneath `{base_dir}/sf_<scale>/gen_<digest>`.
fn ensure_tpcds_data_in(base_dir: &Path, scale_factor: f64) -> Result<()> {
    let provenance = CacheProvenance::current(scale_factor)?;
    let final_dir = provenance.data_dir(base_dir, scale_factor)?;
    if cache_matches(&final_dir, &provenance)? {
        log::info!("[tpcds] reusing existing data at {final_dir:?}");
        return Ok(());
    }

    eprintln!("[tpcds] begin generation (sf={scale_factor}) -> {final_dir:?}");

    let _lock = acquire_generation_lock(base_dir, scale_factor)?;
    // A concurrent generator may have published while this caller waited.
    if cache_matches(&final_dir, &provenance)? {
        return Ok(());
    }

    let temp_root = tempfile::tempdir_in(base_dir).map_err(io_error)?;
    let raw_dir = temp_root.path().join("raw");
    let parquet_dir = temp_root.path().join("parquet");
    fs::create_dir(&raw_dir).map_err(io_error)?;
    fs::create_dir(&parquet_dir).map_err(io_error)?;

    generate_tpcds_raw_dat(&raw_dir, scale_factor)?;
    block_on_datafusion(convert_tpcds_dat_to_parquet(raw_dir, parquet_dir.clone()))?;
    write_cache_marker(&parquet_dir, &provenance)?;
    publish_parquet_dir(&parquet_dir, &final_dir)?;
    temp_root.close().map_err(io_error)
}

fn generate_tpcds_raw_dat(raw_dir: &Path, scale_factor: f64) -> Result<()> {
    validate_tpcds_scale(scale_factor)?;
    let session = Session::new(
        scale_factor,
        path_str(raw_dir)?.to_string(),
        ".dat".to_string(),
        None,
        String::new(),
        '|',
        false,
        false,
        1,
        true,
        compatibility_mode(scale_factor),
    );

    for table in Table::main_tables() {
        generate_tpcds_table(table, &session)?;
    }

    Ok(())
}

fn generate_tpcds_table(table: Table, session: &Session) -> Result<()> {
    macro_rules! generate_tables {
        (
            $($table:ident => $generator:ident),+;
            $($sales:ident => $sales_generator:ident, $returns:ident);+ $(;)?
        ) => {
            match table {
                $(Table::$table => generate_simple_tpcds_table::<$generator>(table, session),)+
                $(Table::$sales => generate_sales_and_returns(
                    table,
                    Table::$returns,
                    session,
                    $sales_generator::consume_child_seeds,
                ),)+
                // Sales generators also emit their corresponding returns.
                _ => Ok(()),
            }
        };
    }

    generate_tables!(
        CallCenter => CallCenterRowGenerator,
        CatalogPage => CatalogPageRowGenerator,
        Customer => CustomerRowGenerator,
        CustomerAddress => CustomerAddressRowGenerator,
        CustomerDemographics => CustomerDemographicsRowGenerator,
        DateDim => DateDimRowGenerator,
        HouseholdDemographics => HouseholdDemographicsRowGenerator,
        IncomeBand => IncomeBandRowGenerator,
        Inventory => InventoryRowGenerator,
        Item => ItemRowGenerator,
        Promotion => PromotionRowGenerator,
        Reason => ReasonRowGenerator,
        ShipMode => ShipModeRowGenerator,
        Store => StoreRowGenerator,
        TimeDim => TimeDimRowGenerator,
        Warehouse => WarehouseRowGenerator,
        WebPage => WebPageRowGenerator,
        WebSite => WebSiteRowGenerator;
        CatalogSales => CatalogSalesRowGenerator, CatalogReturns;
        StoreSales => StoreSalesRowGenerator, StoreReturns;
        WebSales => WebSalesRowGenerator, WebReturns;
    )
}

fn generate_simple_tpcds_table<G: RowGenerator + Default>(
    table: Table,
    session: &Session,
) -> Result<()> {
    let mut generator = G::default();
    let row_count = session.get_scaling().get_row_count(table);
    let path = raw_table_file_path(table, session);
    let mut writer = tpcds_writer(&path)?;
    let mut scratch = Vec::new();

    eprintln!("[tpcds] generating {}", table.get_name());
    for row_number in 1..=row_count {
        let result = map_tpcds_error(
            generator.generate_row_and_child_rows(row_number, session, None, None),
        )?;
        for row in result.get_rows() {
            write_row(row, &mut scratch, &mut writer)?;
        }
        generator.consume_remaining_seeds_for_row();
    }

    writer.flush().map_err(io_error)
}

fn generate_sales_and_returns<G: RowGenerator + Default>(
    sales_table: Table,
    returns_table: Table,
    session: &Session,
    consume_child_seeds: fn(&mut G),
) -> Result<()> {
    let mut generator = G::default();
    let num_orders = session.get_scaling().get_row_count(sales_table);
    let sales_path = raw_table_file_path(sales_table, session);
    let returns_path = raw_table_file_path(returns_table, session);
    let mut sales_writer = tpcds_writer(&sales_path)?;
    let mut returns_writer = tpcds_writer(&returns_path)?;
    let mut scratch = Vec::new();

    eprintln!(
        "[tpcds] generating {} and {}",
        sales_table.get_name(),
        returns_table.get_name()
    );
    let mut row_number = 1_i64;
    while row_number <= num_orders {
        let result = map_tpcds_error(
            generator.generate_row_and_child_rows(row_number, session, None, None),
        )?;
        let rows = result.get_rows();

        if let Some(row) = rows.first() {
            write_row(row, &mut scratch, &mut sales_writer)?;
        }
        if let Some(row) = rows.get(1) {
            write_row(row, &mut scratch, &mut returns_writer)?;
        }

        if result.should_end_row() {
            generator.consume_remaining_seeds_for_row();
            consume_child_seeds(&mut generator);
            row_number += 1;
        }
    }

    sales_writer.flush().map_err(io_error)?;
    returns_writer.flush().map_err(io_error)
}

fn write_row(
    row: &impl TableRow,
    scratch: &mut Vec<u8>,
    writer: &mut impl Write,
) -> Result<()> {
    scratch.clear();
    row.write_to(scratch, '|').map_err(io_error)?;
    if scratch.ends_with(b"|\n") {
        scratch.remove(scratch.len() - 2);
    }
    writer.write_all(scratch).map_err(io_error)
}

fn raw_table_file_path(table: Table, session: &Session) -> PathBuf {
    Path::new(session.get_target_directory()).join(format!(
        "{}{}",
        table.get_name(),
        session.get_suffix()
    ))
}

fn tpcds_writer(path: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(File::create(path).map_err(io_error)?))
}

fn map_tpcds_error<T>(result: tpcdsgen::error::Result<T>) -> Result<T> {
    result.map_err(|error| DataFusionError::Execution(error.to_string()))
}

/// Convert TPC-DS `.dat` files into Parquet tables.
async fn convert_tpcds_dat_to_parquet(
    raw_dir: PathBuf,
    parquet_dir: PathBuf,
) -> Result<()> {
    let config = SessionConfig::new().with_batch_size(8192);
    let ctx = SessionContext::new_with_config(config);

    for table in TPCDS_TABLE_NAMES {
        eprintln!("[tpcds] converting {table} to parquet");
        let schema = get_tpcds_table_schema(table);
        let input = raw_dir.join(format!("{table}.dat"));
        let output = parquet_dir.join(format!("{table}.parquet"));
        let options = CsvReadOptions::new()
            .schema(&schema)
            .has_header(false)
            .delimiter(b'|')
            .file_extension(".dat")
            .null_regex(Some("^$".to_string()));

        let df = ctx.read_csv(path_str(&input)?, options).await?;
        df.write_parquet(path_str(&output)?, DataFrameWriteOptions::new(), None)
            .await?;
    }

    Ok(())
}

fn publish_parquet_dir(parquet_dir: &Path, final_dir: &Path) -> Result<()> {
    let parent = final_dir.parent().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "final TPC-DS data path has no parent: {}",
            final_dir.display()
        ))
    })?;
    fs::create_dir_all(parent).map_err(io_error)?;

    if !final_dir.exists() {
        return fs::rename(parquet_dir, final_dir).map_err(io_error);
    }

    let backup_dir = final_dir.with_file_name(format!(
        ".{}.{}.old",
        final_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("tpcds"),
        std::process::id()
    ));
    if backup_dir.exists() {
        fs::remove_dir_all(&backup_dir).map_err(io_error)?;
    }

    fs::rename(final_dir, &backup_dir).map_err(io_error)?;
    match fs::rename(parquet_dir, final_dir) {
        Ok(()) => {
            fs::remove_dir_all(&backup_dir).map_err(io_error)?;
            Ok(())
        }
        Err(rename_err) => {
            let _ = fs::rename(&backup_dir, final_dir);
            Err(io_error(rename_err))
        }
    }
}

fn acquire_generation_lock(base_dir: &Path, scale_factor: f64) -> Result<File> {
    fs::create_dir_all(base_dir).map_err(io_error)?;
    let path = base_dir.join(format!(
        ".{}.generation.lock",
        tpc_data::scale_dir_name(scale_factor)
    ));
    // Keep the file in place: unlinking it lets waiters lock different inodes.
    // Closing the owned handle releases the lock, including on process exit.
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(io_error)?;
    for _ in 0..1800 {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(fs::TryLockError::WouldBlock) => thread::sleep(Duration::from_secs(1)),
            Err(fs::TryLockError::Error(err)) => return Err(io_error(err)),
        }
    }

    Err(DataFusionError::Execution(format!(
        "timed out waiting for TPC-DS generation lock at {}",
        path.display()
    )))
}

fn block_on_datafusion<F, T>(future: F) -> Result<T>
where
    F: Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    if let Ok(handle) = Handle::try_current() {
        if handle.runtime_flavor() == RuntimeFlavor::CurrentThread {
            // Drive conversion on its own runtime while the caller is blocked.
            thread::spawn(move || {
                Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(io_error)?
                    .block_on(future)
            })
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        } else {
            tokio::task::block_in_place(|| handle.block_on(future))
        }
    } else {
        Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(io_error)?
            .block_on(future)
    }
}

fn path_str(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| {
        DataFusionError::Execution(format!("path is not valid UTF-8: {}", path.display()))
    })
}

fn io_error(error: std::io::Error) -> DataFusionError {
    DataFusionError::Execution(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field};
    use std::fs;

    #[tokio::test]
    async fn block_on_datafusion_runs_on_a_current_thread_runtime() -> Result<()> {
        let value = block_on_datafusion(async {
            tokio::time::sleep(Duration::ZERO).await;
            Ok(42)
        })?;
        assert_eq!(value, 42);
        Ok(())
    }

    #[test]
    fn generation_lock_releases_on_drop_and_reuses_its_file() {
        let temp = tempfile::tempdir().unwrap();
        let guard = acquire_generation_lock(temp.path(), 1.0).unwrap();
        let lock_path = temp.path().join(".sf_1.generation.lock");
        let contender = File::options()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert!(matches!(
            contender.try_lock(),
            Err(fs::TryLockError::WouldBlock)
        ));
        drop(guard);
        contender.try_lock().unwrap();
        let reopened = File::options()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert!(matches!(
            reopened.try_lock(),
            Err(fs::TryLockError::WouldBlock)
        ));
        drop(contender);
        let _reused = acquire_generation_lock(temp.path(), 1.0).unwrap();
    }

    #[test]
    fn cache_requires_matching_provenance_and_every_table() {
        let temp = tempfile::tempdir().unwrap();
        let data = provenance_data_dir(temp.path(), 1.0).unwrap();
        fs::create_dir_all(&data).unwrap();
        for table in TPCDS_TABLE_NAMES {
            fs::write(data.join(format!("{table}.parquet")), b"fixture").unwrap();
        }
        let expected = CacheProvenance::current(1.0).unwrap();
        assert_eq!(
            (&*expected.scale, &*expected.compatibility_mode),
            ("1", "C")
        );
        assert!(!cache_matches(&data, &expected).unwrap());
        write_cache_marker(&data, &expected).unwrap();
        assert!(cache_matches(&data, &expected).unwrap());
        // A caller arriving after publication must reuse these files.
        ensure_tpcds_data_in(temp.path(), 1.0).unwrap();
        assert_eq!(fs::read(data.join("reason.parquet")).unwrap(), b"fixture");

        let original = serde_json::to_value(&expected).unwrap();
        for field in [
            "generator_revision",
            "compatibility_mode",
            "java_reference",
            "scale",
            "schema_sha256",
            "conversion_version",
        ] {
            let mut changed = original.clone();
            changed[field] = if field == "conversion_version" {
                serde_json::json!(0)
            } else {
                serde_json::json!("different")
            };
            fs::write(
                data.join(CACHE_MARKER),
                serde_json::to_vec(&changed).unwrap(),
            )
            .unwrap();
            assert!(!cache_matches(&data, &expected).unwrap(), "{field}");
        }
        fs::write(data.join(CACHE_MARKER), "not JSON").unwrap();
        assert!(!cache_matches(&data, &expected).unwrap());
        write_cache_marker(&data, &expected).unwrap();
        let table_root = data.join("web_returns.parquet");
        fs::write(&table_root, []).unwrap();
        assert!(!cache_matches(&data, &expected).unwrap(), "empty file root");
        fs::remove_file(&table_root).unwrap();
        assert!(!cache_matches(&data, &expected).unwrap(), "missing root");

        fs::create_dir(&table_root).unwrap();
        let shard = table_root.join("part-0.parquet");
        fs::write(&shard, []).unwrap();
        fs::write(table_root.join("_SUCCESS"), b"fixture").unwrap();
        fs::create_dir(table_root.join("not-a-shard.parquet")).unwrap();
        assert!(
            !cache_matches(&data, &expected).unwrap(),
            "no nonempty shard"
        );
        fs::write(&shard, b"fixture").unwrap();
        assert!(cache_matches(&data, &expected).unwrap());

        fs::remove_file(data.join(CACHE_MARKER)).unwrap();
        fs::create_dir(data.join(CACHE_MARKER)).unwrap();
        assert!(cache_matches(&data, &expected).is_err());
    }

    #[test]
    fn schema_fingerprint_tracks_table_and_field_order_and_types() {
        let id = Field::new("id", DataType::Int64, false);
        let value = Field::new("value", DataType::Int32, true);
        let fields = vec![id.clone(), value.clone()];
        let fingerprint =
            |name, fields| schema_fingerprint([(name, Schema::new(fields))]).unwrap();
        let original = fingerprint("table", fields.clone());
        assert_eq!(fingerprint("table", fields.clone()), original);
        for (name, changed) in [
            ("renamed", fields.clone()),
            ("table", vec![value.clone(), id.clone()]),
            (
                "table",
                vec![Field::new("renamed", DataType::Int64, false), value.clone()],
            ),
            (
                "table",
                vec![Field::new("id", DataType::Int32, false), value.clone()],
            ),
            (
                "table",
                vec![Field::new("id", DataType::Int64, true), value],
            ),
        ] {
            assert_ne!(fingerprint(name, changed), original);
        }
        let schema = Schema::new(fields);
        assert_ne!(
            schema_fingerprint([("a", schema.clone()), ("b", schema.clone())]).unwrap(),
            schema_fingerprint([("b", schema.clone()), ("a", schema)]).unwrap()
        );
    }

    #[test]
    fn failed_publication_restores_previous_cache() {
        let temp = tempfile::tempdir().unwrap();
        let final_dir = temp.path().join("final");
        fs::create_dir(&final_dir).unwrap();
        fs::write(final_dir.join(CACHE_MARKER), "previous cache").unwrap();
        assert!(publish_parquet_dir(&temp.path().join("missing"), &final_dir).is_err());
        assert_eq!(
            fs::read_to_string(final_dir.join(CACHE_MARKER)).unwrap(),
            "previous cache"
        );
    }

    #[test]
    fn publishing_new_provenance_preserves_previous_generation() {
        use datafusion::arrow::array::{ArrayRef, Int64Array};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::parquet::arrow::{
            ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder,
        };

        let base_dir = tempfile::tempdir().unwrap();
        let scale_factor = 1.0;
        let current = CacheProvenance::current(scale_factor).unwrap();
        let mut previous = CacheProvenance::current(scale_factor).unwrap();
        previous.conversion_version -= 1;

        let previous_dir = previous.data_dir(base_dir.path(), scale_factor).unwrap();
        let current_dir = provenance_data_dir(base_dir.path(), scale_factor).unwrap();
        assert_ne!(previous_dir, current_dir);
        let scale_dir = tpc_data::scale_data_path(base_dir.path(), scale_factor);
        assert_eq!(previous_dir.parent(), Some(scale_dir.as_path()));
        assert_eq!(current_dir.parent(), Some(scale_dir.as_path()));

        let previous_table = previous_dir.join("reason.parquet");
        let presorted_table = previous_dir.join("presorted/reason.parquet");
        fs::create_dir_all(presorted_table.parent().unwrap()).unwrap();
        write_cache_marker(&previous_dir, &previous).unwrap();
        let staging = tempfile::tempdir_in(base_dir.path()).unwrap();
        let staged_table = staging.path().join("reason.parquet");
        write_cache_marker(staging.path(), &current).unwrap();

        let make_batch = |value: i64| {
            let ids: ArrayRef = std::sync::Arc::new(Int64Array::from(vec![value]));
            RecordBatch::try_from_iter([("id", ids)]).unwrap()
        };
        let previous_batch = make_batch(1);
        let current_batch = make_batch(2);
        for (path, batch) in [
            (&previous_table, &previous_batch),
            (&presorted_table, &previous_batch),
            (&staged_table, &current_batch),
        ] {
            let mut writer =
                ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None)
                    .unwrap();
            writer.write(batch).unwrap();
            writer.close().unwrap();
        }

        let open_reader = ParquetRecordBatchReaderBuilder::try_new(
            File::open(&previous_table).unwrap(),
        )
        .unwrap()
        .build()
        .unwrap();
        publish_parquet_dir(staging.path(), &current_dir).unwrap();

        assert_eq!(
            open_reader
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap(),
            std::slice::from_ref(&previous_batch)
        );
        for (path, expected) in [
            (previous_table, &previous_batch),
            (presorted_table, &previous_batch),
            (current_dir.join("reason.parquet"), &current_batch),
        ] {
            let reader =
                ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
                    .unwrap()
                    .build()
                    .unwrap();
            assert_eq!(
                reader.collect::<std::result::Result<Vec<_>, _>>().unwrap(),
                std::slice::from_ref(expected)
            );
        }
    }

    #[test]
    fn generates_and_converts_single_file_tpcds_dat() {
        use datafusion::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let raw = tempfile::tempdir().unwrap();
        let parquet = tempfile::tempdir().unwrap();

        generate_tpcds_raw_dat(raw.path(), 0.01).unwrap();
        for table in TPCDS_TABLE_NAMES {
            assert!(raw.path().join(format!("{table}.dat")).is_file(), "{table}");
        }
        block_on_datafusion(convert_tpcds_dat_to_parquet(
            raw.path().to_path_buf(),
            parquet.path().to_path_buf(),
        ))
        .unwrap();
        assert!(tpc_data::generated_tables_exist(
            parquet.path(),
            TPCDS_TABLE_NAMES
        ));

        let reason_file = parquet.path().join("reason.parquet");
        let reader =
            ParquetRecordBatchReaderBuilder::try_new(File::open(reason_file).unwrap())
                .unwrap();
        assert_eq!(reader.schema().as_ref(), &get_tpcds_table_schema("reason"));
        assert_eq!(reader.metadata().file_metadata().num_rows(), 1);
    }

    #[test]
    fn write_row_preserves_utf8_and_internal_pipes() {
        let mut scratch = Vec::new();
        let mut writer = BufWriter::new(Vec::new());
        for description in ["CÔTE D'IVOIRE|café", ""] {
            let row = ReasonRow::new(0, 1, "reason".into(), description.into());
            write_row(&row, &mut scratch, &mut writer).unwrap();
        }
        assert_eq!(
            writer.into_inner().unwrap(),
            "1|reason|CÔTE D'IVOIRE|café\n1|reason|\n".as_bytes()
        );
    }

    #[test]
    fn reason_domain_matches_trino_at_supported_scales() {
        use tpcdsgen::distribution::ReturnReasonsDistribution;

        for (scale, count) in [(0.01, 1), (1.0, 75), (10.0, 75)] {
            let mode = compatibility_mode(scale);
            let session = Session::default().with_scale(scale).with_compat_mode(mode);
            assert_eq!(session.get_scaling().get_row_count(Table::Reason), count);
            assert_eq!(
                CacheProvenance::current(scale).unwrap().compatibility_mode,
                format!("{mode:?}")
            );
            if count == 75 {
                assert_eq!(
                    ReturnReasonsDistribution::get_return_reason_at_index(29, mode)
                        .unwrap(),
                    "reason 30"
                );
            }
        }
    }
}
