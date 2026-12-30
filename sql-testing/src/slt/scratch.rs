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

//! Scratch-directory setup and path-isolation checks for SQLLogicTest suites.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use datafusion::common::{DataFusionError, Result};

static SCRATCH_PATH_PATTERN: OnceLock<regex::Regex> = OnceLock::new();

/// Create an empty per-test scratch directory below an absolute `scratch_root`.
pub fn setup_scratch_dir(scratch_root: &Path, relative_test_path: &Path) -> Result<()> {
    if !scratch_root.is_absolute() {
        return Err(DataFusionError::Execution(format!(
            "SQLTests scratch root must be absolute, got '{}'",
            scratch_root.display()
        )));
    }
    let file_stem = relative_test_path.file_stem().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "SQLTests file '{}' has no file stem",
            relative_test_path.display()
        ))
    })?;
    let path = scratch_root.join(file_stem);
    if path.exists() {
        fs::remove_dir_all(&path).map_err(|error| {
            DataFusionError::Execution(format!(
                "Failed to clear SQLTests scratch directory '{}': {error}",
                path.display()
            ))
        })?;
    }
    fs::create_dir_all(&path).map_err(|error| {
        DataFusionError::Execution(format!(
            "Failed to create SQLTests scratch directory '{}': {error}",
            path.display()
        ))
    })?;
    Ok(())
}

/// Verify every `scratch/<stem>/` reference inside each `.slt` file matches
/// that file's stem so concurrent suites never collide on temporary files.
pub fn scratch_file_check(test_files: &[PathBuf]) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    let scratch_pattern = SCRATCH_PATH_PATTERN
        .get_or_init(|| regex::Regex::new(r"scratch/([^/]+)/").unwrap());

    for path in test_files {
        let content = match fs::read_to_string(path) {
            Ok(content) => content,
            Err(e) => {
                errors.push(format!("Failed to read file {}: {e}", path.display()));
                continue;
            }
        };
        let Some(expected_target) =
            path.file_stem().map(|s| s.to_string_lossy().into_owned())
        else {
            errors.push(format!("File {} has no stem", path.display()));
            continue;
        };
        for (line_num, line) in content.lines().enumerate() {
            if let Some(captures) = scratch_pattern.captures(line)
                && let Some(found_target) = captures.get(1)
                && found_target.as_str() != expected_target
            {
                errors.push(format!(
                    "File {}:{}: scratch target '{}' does not match file name '{}'",
                    path.display(),
                    line_num + 1,
                    found_target.as_str(),
                    expected_target
                ));
            }
        }
    }
    Ok(errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_setup_and_check_enforce_isolation() {
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        fs::create_dir(root.join("sample")).unwrap();
        fs::write(root.join("sample/stale.txt"), "stale").unwrap();
        setup_scratch_dir(root, Path::new("execution/sample.slt")).unwrap();
        assert!(!root.join("sample/stale.txt").exists());
        assert!(
            setup_scratch_dir(Path::new("relative"), Path::new("sample.slt")).is_err()
        );

        let good = root.join("good.slt");
        fs::write(&good, "COPY t TO 'scratch/good/out.parquet';\n").unwrap();
        let bad = root.join("bad.slt");
        fs::write(&bad, "COPY t TO 'scratch/other/out.parquet';\n").unwrap();
        let errs = scratch_file_check(&[good, bad]).unwrap();
        assert_eq!(errs.len(), 1);
        assert!(errs[0].contains("does not match file name 'bad'"));
    }
}
