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

//! Scratch-file validation helpers for sqllogictest suites.

use super::common::TestFile;
use datafusion::common::{DataFusionError, Result};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

static SCRATCH_PATH_PATTERN: OnceLock<regex::Regex> = OnceLock::new();

/// Create an empty per-test_case scratch directory below an explicit root.
pub fn setup_scratch_dir(scratch_root: &Path, relative_test_path: &Path) -> Result<()> {
    if !scratch_root.is_absolute() {
        return Err(DataFusionError::Execution(format!(
            "SQLTests scratch root must be absolute, got '{}'",
            scratch_root.display()
        )));
    }

    let file_stem = relative_test_path.file_stem().ok_or_else(|| {
        DataFusionError::Execution(format!(
            "SQLTests test_case '{}' has no file stem",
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

/// Performs scratch file check for all test files.
///
/// Scratch file rule: In each `.slt` test file, temporary files must be placed
/// under a folder whose name matches the test file stem.
/// Example: inside `join.slt`, temporary files must live under
/// `.../scratch/join/`.
///
/// See: <https://github.com/apache/datafusion/tree/main/datafusion/sqllogictest#running-tests-scratchdir>
pub fn scratch_file_check(test_files: &[TestFile]) -> Result<Vec<String>> {
    let mut errors = Vec::new();
    let scratch_pattern = SCRATCH_PATH_PATTERN
        .get_or_init(|| regex::Regex::new(r"scratch/([^/]+)/").unwrap());

    for test_file in test_files {
        let content = match fs::read_to_string(&test_file.path) {
            Ok(content) => content,
            Err(e) => {
                errors.push(format!(
                    "Failed to read file {}: {}",
                    test_file.path.display(),
                    e
                ));
                continue;
            }
        };

        let expected_target = match test_file.path.file_stem() {
            Some(stem) => stem.to_string_lossy().to_string(),
            None => {
                errors.push(format!("File {} has no stem", test_file.path.display()));
                continue;
            }
        };

        for (line_num, line) in content.lines().enumerate() {
            if let Some(captures) = scratch_pattern.captures(line)
                && let Some(found_target) = captures.get(1)
            {
                let found_target = found_target.as_str();
                if found_target != expected_target {
                    errors.push(format!(
                        "File {}:{}: scratch target '{}' does not match file name '{}'",
                        test_file.path.display(),
                        line_num + 1,
                        found_target,
                        expected_target
                    ));
                }
            }
        }
    }

    Ok(errors)
}

#[cfg(test)]
mod tests {
    use super::setup_scratch_dir;
    use std::fs;
    use std::path::Path;

    #[test]
    fn scratch_setup_requires_an_absolute_root_and_clears_only_its_case() {
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        fs::create_dir(root.join("sample")).unwrap();
        fs::write(root.join("sample/stale.txt"), "stale").unwrap();
        fs::write(root.join("unrelated.txt"), "keep").unwrap();
        let cwd = std::env::current_dir().unwrap();
        setup_scratch_dir(root, Path::new("execution/sample.slt")).unwrap();
        assert_eq!(std::env::current_dir().unwrap(), cwd);
        assert!(root.join("sample").is_dir());
        assert!(!root.join("sample/stale.txt").exists());
        assert_eq!(
            fs::read_to_string(root.join("unrelated.txt")).unwrap(),
            "keep"
        );
        let error = setup_scratch_dir(
            Path::new("test_files/scratch"),
            Path::new("execution/sample.slt"),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("scratch root must be absolute"));
        assert!(error.contains("test_files/scratch"));
    }
}
