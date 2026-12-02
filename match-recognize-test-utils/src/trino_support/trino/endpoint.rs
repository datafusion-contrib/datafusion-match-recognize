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

use anyhow::anyhow;

use crate::trino_support::TrinoResult;

/// Validated endpoint passed explicitly to every Trino-backed engine.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct TrinoEndpoint(String);

impl TrinoEndpoint {
    /// Trim whitespace and trailing slashes, requiring an HTTP(S) prefix.
    /// Server connectivity is checked separately during acquisition.
    pub fn try_new(value: impl Into<String>) -> TrinoResult<Self> {
        let value = value.into();
        let value = value.trim().trim_end_matches('/');
        if value.is_empty()
            || !(value.starts_with("http://") || value.starts_with("https://"))
        {
            return Err(anyhow!(
                "Trino endpoint must be a non-empty http(s) URL, got '{value}'"
            ));
        }
        Ok(Self(value.to_string()))
    }

    /// Return the normalized endpoint without a trailing slash.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for TrinoEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit source for a Trino run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TrinoEndpointInput {
    /// Reuse an externally managed endpoint. This process never stops it.
    External(TrinoEndpoint),
    /// Start or reuse the local installation managed by this package.
    LocalManaged { label: String, memory_limit: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_admission_normalizes_http_schemes_and_rejects_missing_scheme() {
        for (raw, expected) in [
            (" http://localhost:8080/ ", "http://localhost:8080"),
            ("https://example.com/", "https://example.com"),
        ] {
            assert_eq!(TrinoEndpoint::try_new(raw).unwrap().as_str(), expected);
        }
        assert!(
            TrinoEndpoint::try_new("localhost:8080")
                .unwrap_err()
                .to_string()
                .contains("http(s) URL")
        );
    }
}
