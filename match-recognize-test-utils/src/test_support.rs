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
use std::num::NonZeroUsize;
use std::time::Duration;
use tempfile::TempDir;

use crate::engines::Options;

/// Write independently authored test_case contents without interpreting their syntax.
pub(crate) fn test_tree(files: &[(&str, &str)]) -> TempDir {
    let tree = tempfile::tempdir().expect("create test_case tree");
    for (relative, contents) in files {
        let path = tree.path().join(relative);
        fs::create_dir_all(path.parent().expect("test_case parent"))
            .expect("create test_case directories");
        fs::write(&path, contents).expect("write test_case");
    }
    tree
}

pub(crate) fn test_options(filters: &[&str], test_threads: usize) -> Options {
    Options {
        complete: false,
        exact_numerics: false,
        filters: filters.iter().map(|filter| (*filter).to_string()).collect(),
        exact_scope: false,
        test_threads: NonZeroUsize::new(test_threads)
            .expect("positive test worker count"),
        timeout: Duration::from_secs(60),
        trino: false,
        duckdb: false,
        substrait: false,
        engine_flags: Default::default(),
    }
}
