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

//! Generation of match-aware DEFINEs. Registered as a child of the common
//! generator so the SQL construction shares one deterministic random state.

use super::rendering::{zero_avg_expr, zero_sum_expr};
use super::*;

impl QueryGenerator {
    pub(super) fn simple_match_aware_define_atom(&mut self, symbol: char) -> String {
        let variant = if matches!(self.profile, FuzzProfile::DeferredHeavy) {
            match self.rng.random_range(0..5) {
                0 | 1 => 4,
                2 | 3 => 5,
                _ => 7,
            }
        } else {
            self.pick_define_atom_variant(&[0, 1, 4, 5, 6, 7])
        };

        match variant {
            6 => format!("COUNT({symbol}.*) >= 0"),
            7 => self.aggregate_define_atom(symbol),
            other => self.static_define_atom_variant(other),
        }
    }

    pub(super) fn generate_match_aware_defines(&mut self) -> String {
        let symbols = self.current_symbols();
        symbols
            .iter()
            .enumerate()
            .map(|(idx, symbol)| {
                let predicate = if matches!(self.profile, FuzzProfile::PathHistoryHeavy) {
                    self.cross_symbol_stateful_aggregate_define_atom(*symbol)
                } else if matches!(self.profile, FuzzProfile::TypeSurfaceHeavy) {
                    if idx == 0 {
                        self.type_surface_define_atom(*symbol)
                    } else if self.rng.random_bool(0.5) {
                        format!(
                            "({}) AND ({})",
                            self.simple_define_atom(*symbol),
                            self.type_surface_define_atom(*symbol)
                        )
                    } else {
                        self.aggregate_define_atom(*symbol)
                    }
                } else if matches!(self.profile, FuzzProfile::MetadataHeavy) {
                    self.simple_define_atom(*symbol)
                } else if matches!(self.profile, FuzzProfile::DeferredHeavy) {
                    match if idx == 0 {
                        0
                    } else {
                        self.rng.random_range(0..6)
                    } {
                        0 => format!(
                            "({}) AND ({})",
                            self.simple_define_atom(*symbol),
                            self.stateful_aggregate_define_atom(*symbol)
                        ),
                        1 => format!(
                            "({}) OR ({})",
                            self.aggregate_define_atom(*symbol),
                            self.stateful_aggregate_define_atom(*symbol)
                        ),
                        2 => self.cross_symbol_aggregate_define_atom(*symbol, "SUM"),
                        3 => self.cross_symbol_aggregate_define_atom(*symbol, "AVG"),
                        4 => self.cross_symbol_stateful_aggregate_define_atom(*symbol),
                        _ => self.stateful_aggregate_define_atom(*symbol),
                    }
                } else if idx == 0 {
                    format!(
                        "({}) AND ({})",
                        self.simple_define_atom(*symbol),
                        self.aggregate_define_atom(*symbol)
                    )
                } else if self.rng.random_bool(0.45) {
                    format!(
                        "({}) OR ({})",
                        self.simple_define_atom(*symbol),
                        self.aggregate_define_atom(*symbol)
                    )
                } else {
                    self.simple_define_atom(*symbol)
                };
                format!("{symbol} AS {predicate}")
            })
            .collect::<Vec<_>>()
            .join(",\n    ")
    }

    pub(super) fn type_surface_define_atom(&mut self, symbol: char) -> String {
        let mut variants = Vec::new();
        if self.has_column_kind(ColumnKind::Decimal) {
            variants.push(0);
            variants.push(1);
        }
        if self.has_column_kind(ColumnKind::Date) {
            variants.push(2);
            variants.push(3);
        }
        if self.has_column_kind(ColumnKind::Text) {
            variants.push(4);
            variants.push(5);
        }
        if variants.is_empty() {
            return self.aggregate_define_atom(symbol);
        }

        match variants[self.rng.random_range(0..variants.len())] {
            0 => {
                let column = self.pick_decimal_column().name;
                format!(
                    "(FIRST({symbol}.{column}) IS NULL OR FIRST({symbol}.{column}) >= 0)"
                )
            }
            1 => {
                let column = self.pick_decimal_column().name;
                format!("(PREV({column}) IS NULL OR {column} >= PREV({column}))")
            }
            2 => {
                let column = self.pick_date_column().name;
                let literal = self.pick_date_literal();
                format!(
                    "(LAST({symbol}.{column}) IS NULL OR LAST({symbol}.{column}) >= DATE '{literal}')"
                )
            }
            3 => {
                let column = self.pick_date_column().name;
                format!("(NEXT({column}) IS NULL OR NEXT({column}) >= {column})")
            }
            4 => {
                let column = self.pick_text_column().name;
                format!("FIRST({symbol}.{column}) IS NOT NULL")
            }
            _ => {
                let column = self.pick_text_column().name;
                format!("(PREV({column}) IS NULL OR {column} IS NOT NULL)")
            }
        }
    }

    pub(super) fn aggregate_define_atom(&mut self, symbol: char) -> String {
        let variant = if matches!(self.profile, FuzzProfile::DeferredHeavy) {
            match self.rng.random_range(0..12) {
                0..=2 => 6,
                3..=4 => 7,
                5..=8 => 8,
                9..=10 => 9,
                other => other - 11,
            }
        } else {
            self.rng.random_range(0..10)
        };

        match variant {
            0 => format!("COUNT({symbol}.*) >= 0"),
            1 => {
                let column = self.pick_exact_integer_column().name;
                format!("(MAX({symbol}.{column}) IS NULL OR MAX({symbol}.{column}) >= 1)")
            }
            2 => {
                let sequence = self.table_profile.order_columns[1];
                format!(
                    "(FIRST({symbol}.{sequence}) IS NULL OR FIRST({symbol}.{sequence}) >= 1)"
                )
            }
            3 => {
                let sequence = self.table_profile.order_columns[1];
                format!(
                    "(LAST({symbol}.{sequence}) IS NULL OR LAST({symbol}.{sequence}) >= 1)"
                )
            }
            4 => {
                let column = self.pick_exact_integer_column().name;
                format!(
                    "({expr} IS NULL OR {expr} >= 0)",
                    expr = zero_sum_expr(symbol, column)
                )
            }
            5 => {
                let column = self.pick_exact_integer_column().name;
                format!(
                    "({expr} IS NULL OR {expr} >= 0)",
                    expr = zero_avg_expr(symbol, column)
                )
            }
            6 => self.cross_symbol_aggregate_define_atom(symbol, "SUM"),
            7 => self.cross_symbol_aggregate_define_atom(symbol, "AVG"),
            8 => self.stateful_aggregate_define_atom(symbol),
            _ => self.cross_symbol_stateful_aggregate_define_atom(symbol),
        }
    }

    pub(super) fn stateful_aggregate_define_atom(&mut self, symbol: char) -> String {
        let column = self.pick_exact_integer_column().name;
        match self.rng.random_range(0..6) {
            0 => format!("COUNT({symbol}.*) >= 2"),
            1 => format!("COUNT({symbol}.*) > 1"),
            2 => format!("COUNT({symbol}.*) = 0"),
            3 => format!("COUNT({symbol}.{column}) >= 1"),
            4 => format!("SUM({symbol}.{column}) >= 1"),
            _ => format!("AVG({symbol}.{column}) >= 1"),
        }
    }

    pub(super) fn cross_symbol_stateful_aggregate_define_atom(
        &mut self,
        current_symbol: char,
    ) -> String {
        let symbols = self.current_symbols();
        let Some(other_symbol) =
            self.stateful_cross_symbol_dependency(&symbols, current_symbol)
        else {
            return self.stateful_aggregate_define_atom(current_symbol);
        };
        if let Some(metadata) = self.pattern_metadata.as_mut() {
            push_tag(&mut metadata.feature_tags, FeatureTag::CrossSymbolAggregate);
        }
        let column = self.pick_exact_integer_column().name;
        let variant = if self.trino_compatible {
            let variants = [0, 1, 2, 5, 6];
            variants[self.rng.random_range(0..variants.len())]
        } else {
            self.rng.random_range(0..7)
        };
        match variant {
            0 => format!("COUNT({other_symbol}.*) >= 2"),
            1 => format!("COUNT({other_symbol}.*) > 1"),
            2 => format!("COUNT({other_symbol}.{column}) >= 1"),
            3 => format!("COUNT(DISTINCT {other_symbol}.{column}) >= 1"),
            4 => {
                format!(
                    "SUM({other_symbol}.{column}) FILTER (WHERE {other_symbol}.{column} >= 1) >= 1"
                )
            }
            5 => format!("SUM({other_symbol}.{column}) >= 1"),
            _ => format!("AVG({other_symbol}.{column}) >= 1"),
        }
    }

    pub(super) fn stateful_cross_symbol_dependency(
        &self,
        symbols: &[char],
        current_symbol: char,
    ) -> Option<char> {
        let anchor = symbols.first().copied()?;
        (current_symbol != anchor).then_some(anchor)
    }

    pub(super) fn cross_symbol_aggregate_define_atom(
        &mut self,
        current_symbol: char,
        aggregate: &str,
    ) -> String {
        if let Some(metadata) = self.pattern_metadata.as_mut() {
            push_tag(&mut metadata.feature_tags, FeatureTag::CrossSymbolAggregate);
        }
        let symbols = self.current_symbols();
        let other_symbol = self.pick_different_symbol(&symbols, current_symbol);
        let column = self.pick_exact_integer_column().name;
        let expr = zero_aggregate_expr(aggregate, other_symbol, column);
        format!("({expr} IS NULL OR {expr} >= 0)")
    }
}

fn zero_aggregate_expr(aggregate: &str, symbol: char, column: &str) -> String {
    match aggregate {
        "SUM" => zero_sum_expr(symbol, column),
        "AVG" => zero_avg_expr(symbol, column),
        other => panic!("unsupported zero-product aggregate {other}"),
    }
}
