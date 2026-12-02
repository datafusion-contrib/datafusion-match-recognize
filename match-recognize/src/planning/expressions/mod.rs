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

//! Common expression-to-column bindings.

use datafusion::logical_expr::Expr;

/// An expression and the name of the column that will contain its result.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NamedExpr {
    pub(crate) expr: Expr,
    pub(crate) name: String,
}

#[cfg(test)]
impl From<(Expr, &str)> for NamedExpr {
    fn from(value: (Expr, &str)) -> Self {
        Self {
            expr: value.0,
            name: value.1.to_string(),
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support;
