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

use datafusion::common::{DataFusionError, Result};

pub(crate) fn reserved<T>(count: usize, label: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|error| {
        DataFusionError::ResourcesExhausted(format!(
            "MATCH_RECOGNIZE could not reserve {count} {label}: {error}"
        ))
    })?;
    Ok(values)
}

pub(crate) fn filled<T: Clone>(count: usize, value: T, label: &str) -> Result<Vec<T>> {
    let mut values = reserved(count, label)?;
    values.resize(count, value);
    Ok(values)
}
