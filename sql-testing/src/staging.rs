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

//! Local port reservation and CSV/Parquet test-data staging utilities.

use std::fs;
use std::net::TcpListener;
use std::path::Path;

use datafusion::common::{Result, exec_datafusion_err};

/// Reserve a currently unused localhost ephemeral TCP port.
pub fn reserve_local_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| exec_datafusion_err!("failed to bind ephemeral port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| exec_datafusion_err!("failed to read local port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

/// Escape single quotes in a filesystem path for embedding inside a SQL
/// single-quoted string literal.
pub fn sql_escape_path(path: &Path) -> String {
    path.to_string_lossy().replace('\'', "''")
}

/// Format rows into a CSV file inside `dir` reusing `buf` and return the
/// single-quote-escaped path string.
pub fn emit_csv<T>(
    dir: &Path,
    buf: &mut String,
    name: &str,
    header: &str,
    rows: &[T],
    mut fmt_row: impl FnMut(&mut String, &T) -> std::fmt::Result,
) -> Result<String> {
    buf.clear();
    buf.push_str(header);
    buf.push('\n');
    for row in rows {
        let _ = fmt_row(buf, row);
    }
    let path = dir.join(name);
    fs::write(&path, buf.as_bytes())?;
    Ok(sql_escape_path(&path))
}

#[cfg(feature = "parquet")]
mod parquet_staging {
    use std::fs::{self, File};
    use std::path::Path;
    use std::sync::Arc;

    use datafusion::arrow::datatypes::SchemaRef;
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::{DataFusionError, Result};
    use datafusion::parquet::arrow::ArrowWriter;

    /// Stream Arrow [`RecordBatch`]es into a single Parquet file at `path`.
    pub fn write_parquet(
        path: &Path,
        schema: SchemaRef,
        batches: &mut dyn Iterator<Item = Result<RecordBatch>>,
    ) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = ArrowWriter::try_new(file, schema, None)?;
        for batch in batches {
            writer.write(&batch?)?;
        }
        writer.close()?;
        Ok(())
    }

    /// Write each [`RecordBatch`] in `shards` as `part-00.parquet`, `part-01.parquet`,
    /// ... inside `dir`.
    pub fn write_parquet_shards(
        dir: &Path,
        schema: &SchemaRef,
        shards: Vec<RecordBatch>,
    ) -> Result<()> {
        fs::create_dir_all(dir).map_err(|e| {
            DataFusionError::Execution(format!("mkdir {}: {e}", dir.display()))
        })?;
        for (idx, batch) in shards.into_iter().enumerate() {
            let path = dir.join(format!("part-{idx:02}.parquet"));
            let file = File::create(&path).map_err(|e| {
                DataFusionError::Execution(format!("create {}: {e}", path.display()))
            })?;
            let mut writer = ArrowWriter::try_new(file, Arc::clone(schema), None)?;
            writer.write(&batch)?;
            writer.close()?;
        }
        Ok(())
    }
}

#[cfg(feature = "parquet")]
pub use parquet_staging::{write_parquet, write_parquet_shards};

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    #[test]
    fn port_escape_and_csv_emit() -> Result<()> {
        let port = reserve_local_port()?;
        assert!(port > 0);
        assert_eq!(sql_escape_path(Path::new("/tmp/a'b.csv")), "/tmp/a''b.csv");

        let dir = tempfile::tempdir()?;
        let mut buf = String::new();
        let escaped = emit_csv(
            dir.path(),
            &mut buf,
            "data.csv",
            "id,val",
            &[(1, "x"), (2, "y")],
            |b, (id, val)| writeln!(b, "{id},{val}"),
        )?;
        assert!(escaped.ends_with("data.csv"));
        assert_eq!(
            fs::read_to_string(dir.path().join("data.csv"))?,
            "id,val\n1,x\n2,y\n"
        );
        Ok(())
    }
}
