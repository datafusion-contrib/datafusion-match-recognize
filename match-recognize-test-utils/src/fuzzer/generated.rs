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

//! Concrete generated pattern and measure records.

use datafusion_match_recognize::planning::{Pattern, Symbol};

/// Pattern symbols used in generated MATCH_RECOGNIZE clauses.
pub(super) const PATTERN_SYMBOLS: &[char] = &['A', 'B', 'C', 'D', 'E'];

#[derive(Debug, Clone)]
pub(super) struct ElementInfo {
    pub(super) pattern: Pattern,
    pub(super) symbols: Vec<char>,
    pub(super) mandatory: bool,
    pub(super) safe_skip_candidate: bool,
}

#[derive(Debug, Clone)]
pub(super) struct Measure {
    pub(super) expr: String,
    pub(super) alias: String,
}

#[derive(Debug, Clone)]
pub(super) struct GeneratedMeasures {
    pub(super) sql: String,
    pub(super) aliases: Vec<String>,
}

pub(super) fn named_symbol(symbol: char) -> Symbol {
    Symbol::Named(symbol.to_string())
}

pub(super) fn named_pattern(symbol: char) -> Pattern {
    Pattern::Symbol(named_symbol(symbol))
}
