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

//! Result types and summary rendering for sqllogictest execution.

use datafusion::common::Result;
use std::path::{Path, PathBuf};

const ERRS_PER_FILE_LIMIT: usize = 10;

/// Result of executing a single test file.
#[derive(Debug, Clone)]
pub struct FileExecutionResult {
    /// Path to the test file.
    pub path: PathBuf,
    /// Number of successful queries/statements.
    pub success: usize,
    /// Number of failed queries/statements.
    pub errors: usize,
    /// List of error messages.
    pub failures: Vec<String>,
}

/// Test execution statistics.
#[derive(Debug, Clone, Default)]
pub struct TestStats {
    pub num_tests: usize,
    pub num_files: usize,
}

/// Print a summary of test execution results.
pub fn print_execution_summary(
    mut results: Vec<Result<FileExecutionResult>>,
    test_directory: &Path,
    num_files: usize,
) -> Result<TestStats> {
    let mut total_success = 0;
    let mut total_errors = 0;
    let mut failed_files = Vec::new();
    let mut table_rows = Vec::new();

    results.sort_by(|a, b| {
        let path_a = match a {
            Ok(r) => r.path.to_string_lossy(),
            Err(_) => "UNKNOWN".into(),
        };
        let path_b = match b {
            Ok(r) => r.path.to_string_lossy(),
            Err(_) => "UNKNOWN".into(),
        };
        path_a.cmp(&path_b)
    });

    for res in results {
        match res {
            Ok(file_res) => {
                total_success += file_res.success;
                total_errors += file_res.errors;
                let status = if file_res.errors > 0 { "FAIL" } else { "OK" };

                let display_path = file_res
                    .path
                    .strip_prefix(test_directory)
                    .unwrap_or(&file_res.path)
                    .to_string_lossy();
                let path_len = display_path.chars().count();
                let display_path = if path_len > 38 {
                    let suffix: String =
                        display_path.chars().skip(path_len - 35).collect();
                    format!("...{suffix}")
                } else {
                    display_path.to_string()
                };

                table_rows.push((
                    display_path,
                    file_res.success,
                    file_res.errors,
                    status,
                ));

                if file_res.errors > 0 {
                    failed_files.push((file_res.path.clone(), file_res.failures));
                }
            }
            Err(e) => {
                table_rows.push(("UNKNOWN".to_string(), 0, 1, "ERROR"));
                total_errors += 1;
                failed_files.push((PathBuf::from("UNKNOWN"), vec![e.to_string()]));
            }
        }
    }

    if !failed_files.is_empty() {
        println!("\nFailure details:");
        for (path, errors) in &failed_files {
            println!("\nFile: {}", path.display());
            for (i, err) in errors.iter().enumerate() {
                if i >= ERRS_PER_FILE_LIMIT {
                    println!(
                        "... other {} errors in {} not shown ...",
                        errors.len() - ERRS_PER_FILE_LIMIT,
                        path.display()
                    );
                    break;
                }
                println!("{}. {}", i + 1, err);
            }
        }
    }

    println!("\n{:-<80}", "");
    println!(
        "{:<40} | {:<10} | {:<10} | {:<10}",
        "File", "Success", "Errors", "Status"
    );
    println!("{:-<80}", "");

    for (display_path, success, errors, status) in table_rows {
        println!("{display_path:<40} | {success:<10} | {errors:<10} | {status:<10}");
    }

    println!("{:-<80}", "");
    println!(
        "{:<40} | {:<10} | {:<10} |",
        "Total", total_success, total_errors
    );
    println!("{:-<80}", "");

    if !failed_files.is_empty() {
        datafusion::common::exec_err!("{} failures", total_errors)
    } else {
        Ok(TestStats {
            num_tests: total_success,
            num_files,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_handles_long_unicode_paths() {
        let path = PathBuf::from(format!("{}.slt", "é".repeat(40)));
        let result = FileExecutionResult {
            path,
            success: 2,
            errors: 0,
            failures: Vec::new(),
        };
        let stats = print_execution_summary(vec![Ok(result)], Path::new("."), 1)
            .expect("Unicode paths must not panic during truncation");
        assert_eq!(stats.num_tests, 2);
        assert_eq!(stats.num_files, 1);
    }
}
