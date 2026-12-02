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

//! Cached pre-sorted Parquet materialization and table rebinding for `--presorted`.

use crate::cli::engines::{CoreEngine, Engine, EngineSpec};
use crate::cli::results::sha256_hex;
use crate::cli::shared::BenchmarkPresort;
use anyhow::{Context, Result, bail};
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::logical_expr::SortExpr;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext, col};
use match_recognize_test_utils::tpc_data::{TpcDataset, workspace_tpc_data_path};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Parse a SQL `ORDER BY` clause (`col [ASC|DESC] [NULLS FIRST|NULLS LAST], ...`)
/// into DataFusion logical [`SortExpr`]s for `ParquetReadOptions::file_sort_order`.
pub fn parse_sort_exprs(order_by_sql: &str) -> Result<Vec<SortExpr>> {
    let mut exprs = Vec::new();
    for raw_item in order_by_sql.split(',') {
        let trimmed = raw_item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let column_name = tokens[0].trim_matches('"');
        anyhow::ensure!(
            !column_name.is_empty(),
            "empty column name in BENCHMARK_PRESORT order clause '{order_by_sql}'"
        );
        let mut asc = true;
        let mut nulls_first: Option<bool> = None;
        let mut idx = 1;
        while idx < tokens.len() {
            match tokens[idx].to_ascii_uppercase().as_str() {
                "ASC" => {
                    asc = true;
                    idx += 1;
                }
                "DESC" => {
                    asc = false;
                    idx += 1;
                }
                "NULLS" => {
                    let Some(dir) = tokens.get(idx + 1) else {
                        bail!(
                            "incomplete NULLS clause in BENCHMARK_PRESORT '{order_by_sql}'"
                        );
                    };
                    match dir.to_ascii_uppercase().as_str() {
                        "FIRST" => nulls_first = Some(true),
                        "LAST" => nulls_first = Some(false),
                        other => bail!(
                            "unexpected token '{other}' after NULLS in BENCHMARK_PRESORT '{order_by_sql}'"
                        ),
                    }
                    idx += 2;
                }
                other => {
                    bail!(
                        "unsupported token '{other}' in BENCHMARK_PRESORT '{order_by_sql}'"
                    );
                }
            }
        }
        // Match DataFusion/SQL default ordering when NULLS FIRST/LAST is omitted:
        // ASC defaults to NULLS LAST; DESC defaults to NULLS FIRST.
        let nulls_first = nulls_first.unwrap_or(!asc);
        exprs.push(col(column_name).sort(asc, nulls_first));
    }
    anyhow::ensure!(
        !exprs.is_empty(),
        "BENCHMARK_PRESORT produced no sort expressions from '{order_by_sql}'"
    );
    Ok(exprs)
}

/// Deterministic cache path for a materialized pre-sorted Parquet table.
pub fn presorted_parquet_path(
    dataset: TpcDataset,
    scale_factor: f64,
    spec: &BenchmarkPresort,
) -> PathBuf {
    let base_dir = workspace_tpc_data_path(dataset, scale_factor).join("presorted");
    let order_sql = spec.full_order_by_sql();
    let mut hasher = Sha256::new();
    hasher.update(spec.table.as_bytes());
    hasher.update(b"\0");
    hasher.update(order_sql.as_bytes());
    let digest = sha256_hex(hasher);
    let short_hash = &digest[..16];
    let sanitized_table: String = spec
        .table
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    base_dir.join(format!("{sanitized_table}_{short_hash}.parquet"))
}

fn base_parquet_path(dataset: TpcDataset, scale_factor: f64, table: &str) -> PathBuf {
    workspace_tpc_data_path(dataset, scale_factor).join(format!("{table}.parquet"))
}

/// Ensure a single-file globally sorted Parquet copy of `spec.table` exists on disk.
pub async fn ensure_presorted_parquet(
    dataset: TpcDataset,
    scale_factor: f64,
    spec: &BenchmarkPresort,
) -> Result<PathBuf> {
    let dest = presorted_parquet_path(dataset, scale_factor, spec);
    if dest.exists() {
        return Ok(dest);
    }

    let source = base_parquet_path(dataset, scale_factor, &spec.table);
    anyhow::ensure!(
        source.exists(),
        "base Parquet file for presort table '{}' not found at {}",
        spec.table,
        source.display()
    );

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!("creating presorted cache directory {}", parent.display())
        })?;
    }

    let order_sql = spec.full_order_by_sql();
    print!(
        "  [presort] materializing {} ORDER BY {} -> {}...",
        spec.table,
        order_sql,
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("presorted.parquet")
    );
    io::stdout().flush().ok();
    let start = Instant::now();

    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(8192));
    let source_str = source
        .to_str()
        .context("non-UTF-8 base Parquet path for presort")?;
    ctx.register_parquet(&spec.table, source_str, ParquetReadOptions::default())
        .await
        .with_context(|| {
            format!("registering base table '{}' for presort", spec.table)
        })?;

    let quoted_table = format!("\"{}\"", spec.table.replace('"', "\"\""));
    let sql = format!("SELECT * FROM {quoted_table} ORDER BY {order_sql}");
    let df = ctx
        .sql(&sql)
        .await
        .with_context(|| format!("planning presort query: {sql}"))?;

    let tmp_name = format!(
        ".{}.tmp.{}",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("presorted.parquet"),
        std::process::id()
    );
    let tmp_path = dest.with_file_name(tmp_name);
    let tmp_str = tmp_path
        .to_str()
        .context("non-UTF-8 temporary presort Parquet path")?;

    let write_result = df
        .write_parquet(
            tmp_str,
            DataFrameWriteOptions::new().with_single_file_output(true),
            None,
        )
        .await;
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(error).with_context(|| {
            format!("writing presorted Parquet file {}", tmp_path.display())
        });
    }

    fs::rename(&tmp_path, &dest).with_context(|| {
        format!(
            "moving temporary presorted Parquet {} -> {}",
            tmp_path.display(),
            dest.display()
        )
    })?;

    println!(" done ({:.2}s)", start.elapsed().as_secs_f64());
    Ok(dest)
}

/// Manages active pre-sorted table bindings across a sequence of queries.
pub struct PresortSession {
    dataset: TpcDataset,
    scale_factor: f64,
    active: Option<BenchmarkPresort>,
}

impl PresortSession {
    pub fn new(dataset: TpcDataset, scale_factor: f64) -> Self {
        Self {
            dataset,
            scale_factor,
            active: None,
        }
    }

    /// Ensure every selected engine supports Parquet-backed pre-sorted rebinding.
    pub fn validate_engines(specs: &[EngineSpec]) -> Result<()> {
        for spec in specs {
            if spec.core == CoreEngine::Trino {
                bail!(
                    "--presorted requires Parquet-backed engines (DataFusion, Substrait, or DuckDB); Trino's in-memory catalog does not expose declared sort order"
                );
            }
        }
        Ok(())
    }

    /// Rebind active engines to match `spec`, restoring any previous override when
    /// switching tables or running a query without `BENCHMARK_PRESORT`.
    pub async fn apply(
        &mut self,
        spec: Option<&BenchmarkPresort>,
        engines: &mut [(String, Engine)],
    ) -> Result<()> {
        if spec == self.active.as_ref() {
            return Ok(());
        }

        if let Some(previous) = self.active.take()
            && spec.is_none_or(|next| next.table != previous.table)
        {
            let base_path =
                base_parquet_path(self.dataset, self.scale_factor, &previous.table);
            rebind_all(engines, &previous.table, &base_path, None).await?;
        }

        if let Some(spec) = spec {
            let path =
                ensure_presorted_parquet(self.dataset, self.scale_factor, spec).await?;
            let sort_exprs = parse_sort_exprs(spec.full_order_by_sql())?;
            rebind_all(engines, &spec.table, &path, Some(&sort_exprs)).await?;
            self.active = Some(spec.clone());
        }

        Ok(())
    }
}

async fn rebind_all(
    engines: &mut [(String, Engine)],
    table: &str,
    path: &Path,
    file_sort_order: Option<&[SortExpr]>,
) -> Result<()> {
    for (display_name, engine) in engines {
        engine
            .rebind_parquet_table(table, path, file_sort_order)
            .await
            .with_context(|| {
                format!(
                    "rebinding table '{table}' to {} on engine '{display_name}'",
                    path.display()
                )
            })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sort_exprs_handles_directions_and_null_ordering() {
        let exprs = parse_sort_exprs(
            "l_suppkey ASC, l_shipdate DESC, l_orderkey ASC NULLS FIRST, l_linenumber DESC NULLS LAST",
        )
        .unwrap();
        assert_eq!(exprs.len(), 4);
        assert!(exprs[0].asc && !exprs[0].nulls_first);
        assert!(!exprs[1].asc && exprs[1].nulls_first);
        assert!(exprs[2].asc && exprs[2].nulls_first);
        assert!(!exprs[3].asc && !exprs[3].nulls_first);
    }

    #[test]
    fn presort_cache_path_shares_identical_full_orderings() {
        let partitioned =
            BenchmarkPresort::parse(" lineitem | , l_orderkey , ; l_linenumber ASC , ")
                .unwrap();
        let unpartitioned =
            BenchmarkPresort::parse("; l_orderkey ASC, l_linenumber ASC").unwrap();
        assert_eq!(partitioned, unpartitioned);
        assert_eq!(
            partitioned.full_order_by_sql(),
            "l_orderkey ASC, l_linenumber ASC"
        );
        assert_eq!(
            presorted_parquet_path(TpcDataset::Tpch, 0.01, &partitioned),
            presorted_parquet_path(TpcDataset::Tpch, 0.01, &unpartitioned),
        );
    }

    #[test]
    fn validate_engines_rejects_trino_for_presorted() {
        assert!(PresortSession::validate_engines(&[EngineSpec::datafusion()]).is_ok());
        assert!(PresortSession::validate_engines(&[EngineSpec::duckdb()]).is_ok());
        assert!(PresortSession::validate_engines(&[EngineSpec::substrait()]).is_ok());
        let err = PresortSession::validate_engines(&[EngineSpec::trino()]).unwrap_err();
        assert!(err.to_string().contains("--presorted"), "{err:#}");
    }
}
