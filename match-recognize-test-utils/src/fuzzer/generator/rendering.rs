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

//! Rows-per-match, measure, output, and predicate rendering.

use super::*;

impl QueryGenerator {
    pub(super) fn generate_rows_per_match(&mut self, one_row_per_match: bool) -> String {
        if one_row_per_match {
            return "ONE ROW PER MATCH".to_string();
        }

        match self.profile {
            FuzzProfile::EmptyHeavy => {
                return if self.rng.random_bool(0.5) {
                    "ALL ROWS PER MATCH SHOW EMPTY MATCHES".to_string()
                } else {
                    "ALL ROWS PER MATCH OMIT EMPTY MATCHES".to_string()
                };
            }
            FuzzProfile::ExclusionHeavy => {
                return match self.rng.random_range(0..3) {
                    0 => "ALL ROWS PER MATCH".to_string(),
                    1 => "ALL ROWS PER MATCH SHOW EMPTY MATCHES".to_string(),
                    _ => "ALL ROWS PER MATCH OMIT EMPTY MATCHES".to_string(),
                };
            }
            FuzzProfile::SkipHeavy => {
                if self.rng.random_bool(0.65) {
                    return "ALL ROWS PER MATCH".to_string();
                }
            }
            FuzzProfile::PathHistoryHeavy => {
                return if self.rng.random_bool(0.75) {
                    "ALL ROWS PER MATCH".to_string()
                } else {
                    "ALL ROWS PER MATCH OMIT EMPTY MATCHES".to_string()
                };
            }
            FuzzProfile::TypeSurfaceHeavy => {
                return "ALL ROWS PER MATCH".to_string();
            }
            FuzzProfile::MetadataHeavy => {
                return "ALL ROWS PER MATCH".to_string();
            }
            _ => {}
        }

        match self.rng.random_range(0..4) {
            0 => "ALL ROWS PER MATCH".to_string(),
            1 => "ALL ROWS PER MATCH WITH UNMATCHED ROWS".to_string(),
            2 => "ALL ROWS PER MATCH SHOW EMPTY MATCHES".to_string(),
            _ => "ALL ROWS PER MATCH OMIT EMPTY MATCHES".to_string(),
        }
    }

    pub(super) fn generate_measures(
        &mut self,
        one_row_per_match: bool,
    ) -> GeneratedMeasures {
        let symbols = self.current_symbols();
        let key = self.table_profile.order_columns[0];
        let sequence = self.table_profile.order_columns[1];
        let mut measures = vec![
            Measure {
                expr: "MATCH_NUMBER()".to_string(),
                alias: "m_match".to_string(),
            },
            Measure {
                expr: format!("FIRST({key})"),
                alias: "m_start_order".to_string(),
            },
            Measure {
                expr: format!("FIRST({sequence})"),
                alias: "m_start_line".to_string(),
            },
            Measure {
                expr: "COUNT(*)".to_string(),
                alias: "m_rows".to_string(),
            },
        ];

        if !one_row_per_match {
            measures.push(Measure {
                expr: "CLASSIFIER()".to_string(),
                alias: "m_class".to_string(),
            });
            if !self.trino_compatible {
                measures.push(Measure {
                    expr: "MATCH_SEQUENCE_NUMBER()".to_string(),
                    alias: "m_seq".to_string(),
                });
            }
        }

        if !self.trino_compatible
            && self.pattern_metadata.as_ref().is_some_and(|metadata| {
                metadata.feature_tags().contains(&FeatureTag::Exclusion)
            })
        {
            measures.push(Measure {
                expr: "EXCLUDED()".to_string(),
                alias: "m_excluded".to_string(),
            });
        }

        let mut next_extra_idx = 0;
        if matches!(self.profile, FuzzProfile::TypeSurfaceHeavy) {
            let typed_measures = self.type_surface_measures(&symbols);
            next_extra_idx = typed_measures.len();
            measures.extend(typed_measures);
        }

        let extra_count = if matches!(
            self.profile,
            FuzzProfile::TypeSurfaceHeavy | FuzzProfile::MetadataHeavy
        ) {
            self.rng.random_range(0..=1)
        } else {
            self.rng.random_range(1..=3)
        };
        for idx in next_extra_idx..next_extra_idx + extra_count {
            measures.push(self.random_extra_measure(&symbols, idx));
        }

        GeneratedMeasures {
            sql: measures
                .iter()
                .map(|measure| format!("{} AS {}", measure.expr, measure.alias))
                .collect::<Vec<_>>()
                .join(",\n    "),
            aliases: measures.into_iter().map(|measure| measure.alias).collect(),
        }
    }

    pub(super) fn random_extra_measure(
        &mut self,
        symbols: &[char],
        idx: usize,
    ) -> Measure {
        let symbol = symbols[self.rng.random_range(0..symbols.len())];
        let int_col = self.pick_exact_integer_column().name;
        let alias = format!("m_extra_{idx}");

        let variant = if matches!(self.profile, FuzzProfile::PathHistoryHeavy) {
            match self.rng.random_range(0..8) {
                0 | 1 => 5,
                2 | 3 => 6,
                4 => 9,
                5 => 10,
                6 => 0,
                _ => 7,
            }
        } else if matches!(self.profile, FuzzProfile::DeferredHeavy) {
            match self.rng.random_range(0..8) {
                0 | 1 => 5,
                2 | 3 => 6,
                4 => 9,
                5 => 10,
                6 => 0,
                _ => 1,
            }
        } else {
            self.rng.random_range(0..11)
        };

        let expr = match variant {
            0 => format!("COUNT({symbol}.*)"),
            1 => format!("MIN({symbol}.{int_col})"),
            2 => format!("MAX({symbol}.{int_col})"),
            3 => format!("FIRST({symbol}.{int_col})"),
            4 => format!("LAST({symbol}.{int_col})"),
            5 => self.navigation_measure_expr("PREV", symbol, int_col),
            6 => self.navigation_measure_expr("NEXT", symbol, int_col),
            7 => zero_sum_expr(symbol, int_col),
            8 => format!("CAST({} AS BIGINT)", zero_avg_expr(symbol, int_col)),
            9 => format!("SUM({symbol}.{int_col})"),
            _ => format!(
                "CAST(AVG({} + CAST(1 AS DOUBLE)) AS BIGINT)",
                zero_double_product_expr(symbol, int_col)
            ),
        };

        Measure { expr, alias }
    }

    pub(super) fn type_surface_measures(&mut self, symbols: &[char]) -> Vec<Measure> {
        let mut measures = Vec::new();
        let mut symbol_idx = 0;

        for (kind, agg, nav, label) in [
            (ColumnKind::Decimal, "FIRST", "NEXT", "decimal"),
            (ColumnKind::Date, "LAST", "PREV", "date"),
            (ColumnKind::Text, "FIRST", "NEXT", "text"),
        ] {
            if !self.has_column_kind(kind) {
                continue;
            }
            let column = self.pick_column(kind).name;
            let aggregate_symbol = symbols[symbol_idx % symbols.len()];
            let navigation_symbol = symbols[(symbol_idx + 1) % symbols.len()];
            symbol_idx += 2;
            measures.push(Measure {
                expr: format!("{agg}({aggregate_symbol}.{column})"),
                alias: format!("m_{label}_{}", agg.to_ascii_lowercase()),
            });
            measures.push(Measure {
                expr: format!("{nav}({navigation_symbol}.{column}, 1)"),
                alias: format!("m_{label}_{}", nav.to_ascii_lowercase()),
            });
        }

        measures
    }

    fn navigation_measure_expr(
        &mut self,
        func: &str,
        symbol: char,
        column: &str,
    ) -> String {
        if self.trino_compatible {
            format!(
                "{func}({symbol}.{column}, {})",
                self.rng.random_range(1..=2)
            )
        } else if self.rng.random_bool(0.5) {
            format!("{func}({symbol}.{column}, 1, 0)")
        } else {
            format!("{func}({symbol}.{column}, 2, NULL)")
        }
    }

    pub(super) fn generate_output_columns(
        &mut self,
        one_row_per_match: bool,
        measure_aliases: &[String],
    ) -> Vec<String> {
        let mut columns = if one_row_per_match {
            Vec::new()
        } else {
            let mut columns = vec![
                self.table_profile.order_columns[0].to_string(),
                self.table_profile.order_columns[1].to_string(),
            ];
            if self.rng.random_bool(0.35)
                && let Some(column) = self.table_profile.optional_output_column
            {
                columns.push(column.to_string());
            }
            columns
        };

        columns.extend(measure_aliases.iter().cloned());
        columns
    }

    pub(super) fn order_by_clause(&mut self, cols: &[impl AsRef<str>]) -> String {
        let clauses = cols
            .iter()
            .map(|col| format!("{} {}", col.as_ref(), self.random_sort_spec()))
            .collect::<Vec<_>>()
            .join(", ");
        format!("ORDER BY {clauses}")
    }

    pub(super) fn random_sort_spec(&mut self) -> String {
        if self.rng.random_bool(0.28) {
            let nulls = if self.rng.random_bool(0.5) {
                "NULLS FIRST"
            } else {
                "NULLS LAST"
            };
            format!("DESC {nulls}")
        } else if self.rng.random_bool(0.5) {
            let nulls = if self.rng.random_bool(0.5) {
                "NULLS FIRST"
            } else {
                "NULLS LAST"
            };
            format!("ASC {nulls}")
        } else {
            "ASC".to_string()
        }
    }

    pub(super) fn simple_define_atom(&mut self, symbol: char) -> String {
        if self.define_generation == DefineGeneration::MatchAware {
            return self.simple_match_aware_define_atom(symbol);
        }
        let variant = self.pick_define_atom_variant(&[0, 1, 4, 5]);
        self.static_define_atom_variant(variant)
    }

    pub(super) fn pick_define_atom_variant(&mut self, base: &[u8]) -> u8 {
        let mut variants = base.to_vec();
        if self.has_column_kind(ColumnKind::Text) {
            variants.push(2);
        }
        if self.has_column_kind(ColumnKind::Date) {
            variants.push(3);
        }
        variants[self.rng.random_range(0..variants.len())]
    }

    pub(super) fn static_define_atom_variant(&mut self, variant: u8) -> String {
        let sequence = self.table_profile.order_columns[1];
        match variant {
            0 => "TRUE".to_string(),
            1 => format!("{} >= 1", self.pick_exact_integer_column().name),
            2 => format!("{} IS NOT NULL", self.pick_text_column().name),
            3 => format!(
                "{} >= DATE '{}'",
                self.pick_date_column().name,
                self.pick_date_literal()
            ),
            4 => format!("(PREV({sequence}) IS NULL OR PREV({sequence}) <= {sequence})"),
            5 => format!("(NEXT({sequence}) IS NULL OR NEXT({sequence}) >= {sequence})"),
            _ => unreachable!("only input-dependent DEFINE variants are selected"),
        }
    }

    pub(super) fn current_symbols(&self) -> Vec<char> {
        self.pattern_metadata
            .as_ref()
            .map(|metadata| metadata.symbols().to_vec())
            .filter(|symbols| !symbols.is_empty())
            .unwrap_or_else(|| vec!['A', 'B'])
    }

    pub(super) fn pick_symbol(&mut self, symbols: &[char]) -> char {
        symbols[self.rng.random_range(0..symbols.len())]
    }

    pub(super) fn pick_different_symbol(
        &mut self,
        symbols: &[char],
        excluded: char,
    ) -> char {
        let mut candidates = symbols
            .iter()
            .copied()
            .filter(|symbol| *symbol != excluded)
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            candidates.push(excluded);
        }
        candidates[self.rng.random_range(0..candidates.len())]
    }

    pub(super) fn pick_unique_symbols(
        &mut self,
        symbols: &[char],
        min_count: usize,
        max_count: usize,
    ) -> Vec<char> {
        let max_count = max_count.min(symbols.len());
        let count = self.rng.random_range(min_count..=max_count);
        let mut candidates = symbols.to_vec();
        let mut selected = Vec::with_capacity(count);
        for _ in 0..count {
            let idx = self.rng.random_range(0..candidates.len());
            selected.push(candidates.remove(idx));
        }
        selected
    }
}

pub(super) fn zero_sum_expr(symbol: char, column: &str) -> String {
    format!("SUM(CAST({symbol}.{column} AS BIGINT) * CAST(0 AS BIGINT))")
}

pub(super) fn zero_avg_expr(symbol: char, column: &str) -> String {
    format!("AVG({})", zero_double_product_expr(symbol, column))
}

pub(super) fn zero_double_product_expr(symbol: char, column: &str) -> String {
    format!("CAST({symbol}.{column} AS DOUBLE) * CAST(0 AS DOUBLE)")
}

pub(super) fn sorted_unique_symbols(elements: &[ElementInfo]) -> Vec<char> {
    let mut symbols = elements
        .iter()
        .flat_map(|element| element.symbols.iter().copied())
        .collect::<Vec<_>>();
    symbols.sort_unstable();
    symbols.dedup();
    symbols
}
