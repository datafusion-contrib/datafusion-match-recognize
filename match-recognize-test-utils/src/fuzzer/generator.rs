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

//! Query generator for MATCH_RECOGNIZE fuzz testing.
//!
//! The generator builds typed fragments from a TPC-derived table schema and the
//! pattern AST. This produces valid SQL while still varying patterns, metadata,
//! navigation, and aggregate predicates. Trino-compatible mode omits functions
//! that Trino does not provide. Single-engine runs keep those DataFusion-only
//! cases.
//!
//! Input limits are derived from the seed without consuming random state. The
//! same seed therefore reproduces both the query and whether its input crosses
//! common batch sizes. Expensive combinations, including restart-heavy
//! `ALL ROWS`, empty matches, `PERMUTE` with repetition, and cross-symbol
//! aggregate `DEFINE`, use lower limits so comparison runs finish reliably.

use std::collections::BTreeSet;

use crate::tpc_data::TpcDataset;
use datafusion_match_recognize::planning::{Pattern, RepetitionQuantifier, Symbol};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub use super::features::{FeatureTag, PatternMetadata, QueryFeatureTag, QueryMetadata};
pub use super::profile::FuzzProfile;

use super::features::QueryMetadataInput;
use super::features::push_tag;
use super::generated::{
    ElementInfo, GeneratedMeasures, Measure, PATTERN_SYMBOLS, named_pattern, named_symbol,
};

mod data_shape;
mod grammar;
mod rendering;
mod stateful;

/// Semantic DEFINE grammar; independent of pattern/data risk profiles.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum)]
pub enum DefineGeneration {
    Static,
    #[default]
    MatchAware,
}

impl DefineGeneration {
    pub fn name(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::MatchAware => "match-aware",
        }
    }
}

use data_shape::{default_table_profile, normal_input_limit_for_seed};

const NORMAL_INPUT_LIMIT: u32 = 2_000;
const NORMAL_BOUNDARY_INPUT_LIMITS: [u32; 3] = [8_193, 16_385, 32_769];
const RESTART_HEAVY_INPUT_LIMIT: u32 = 1_024;
const PATH_HISTORY_INPUT_LIMIT: u32 = 64;

/// Small, self-contained input and raw pattern for independent precedence checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrecedenceCase {
    pub pattern: Pattern,
    /// Each row contains the truth values for A, B and C, in that order.
    pub partitions: Vec<Vec<[bool; 3]>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColumnKind {
    ExactInteger,
    Decimal,
    Date,
    Text,
}

#[derive(Debug, Clone, Copy)]
struct Column {
    name: &'static str,
    kind: ColumnKind,
}

#[derive(Debug, Clone, Copy)]
struct TableProfile {
    name: &'static str,
    columns: &'static [Column],
    order_columns: [&'static str; 2],
    partition_columns: &'static [&'static str],
    optional_output_column: Option<&'static str>,
}

/// Query generator that maintains deterministic random state.
pub struct QueryGenerator {
    rng: ChaCha8Rng,
    seed: u64,
    dataset: TpcDataset,
    table_profile: &'static TableProfile,
    /// Pattern metadata for the most recently generated pattern.
    pub pattern_metadata: Option<PatternMetadata>,
    /// Precedence mode generates bounded queries over per-row symbol truth values.
    pub precedence_mode: bool,
    /// Query metadata for the most recently generated complete query.
    pub query_metadata: Option<QueryMetadata>,
    profile: FuzzProfile,
    define_generation: DefineGeneration,
    trino_compatible: bool,
    generated_input_limit: Option<u32>,
    precedence_case: Option<PrecedenceCase>,
}

impl QueryGenerator {
    /// Create a new generator with a seed in default mode.
    pub fn new(seed: u64) -> Self {
        Self::new_with_mode(seed, false)
    }

    /// Create a new generator with a seed and precedence mode flag.
    pub fn new_with_mode(seed: u64, precedence_mode: bool) -> Self {
        Self::new_for_dataset(seed, precedence_mode, TpcDataset::Tpch)
    }

    /// Create a new generator for a selected TPC-derived dataset family.
    pub fn new_for_dataset(
        seed: u64,
        precedence_mode: bool,
        dataset: TpcDataset,
    ) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            seed,
            dataset,
            table_profile: default_table_profile(dataset),
            pattern_metadata: None,
            precedence_mode,
            query_metadata: None,
            profile: FuzzProfile::Balanced,
            define_generation: DefineGeneration::default(),
            trino_compatible: false,
            generated_input_limit: None,
            precedence_case: None,
        }
    }

    /// Configure SQL generation for Trino differential compatibility.
    ///
    /// DataFusion-only runs keep DataFusion-specific metadata functions in the
    /// search space. Differential runs with Trino selected use this mode to
    /// avoid unsupported functions and visible partition-end empty matches.
    pub fn with_trino_compatibility(mut self, enabled: bool) -> Self {
        self.trino_compatible = enabled;
        self
    }

    /// Configure risk-focused generation.
    pub fn with_profile(mut self, profile: FuzzProfile) -> Self {
        self.profile = profile;
        self
    }

    pub fn with_define_generation(mut self, generation: DefineGeneration) -> Self {
        self.define_generation = generation;
        self
    }

    /// Generate a complete MATCH_RECOGNIZE query.
    pub fn generate_query(&mut self) -> String {
        self.select_table_profile();
        if self.precedence_mode {
            self.generate_precedence_query()
        } else {
            self.generate_normal_query()
        }
    }

    /// Returns the currently selected table name.
    pub fn table_name(&self) -> &'static str {
        self.table_profile.name
    }

    /// Returns the input row limit used by the most recently generated query.
    pub fn generated_input_limit(&self) -> u32 {
        self.generated_input_limit.unwrap_or_else(|| {
            if self.precedence_mode {
                16
            } else {
                normal_input_limit_for_seed(self.seed, self.profile)
            }
        })
    }

    /// Returns true when the selected input is large enough to cross normal
    /// batch sizes.
    pub fn uses_boundary_stress_input(&self) -> bool {
        !self.precedence_mode && self.generated_input_limit() > NORMAL_INPUT_LIMIT
    }

    /// Return the exact AST and input of the last precedence query.
    pub fn precedence_case(&self) -> Option<&PrecedenceCase> {
        self.precedence_case.as_ref()
    }

    fn generate_precedence_query(&mut self) -> String {
        let (pattern, metadata) = self.generate_precedence_pattern();
        self.pattern_metadata = Some(metadata);
        let defines = self.generate_defines();
        let partitions = (0..self.rng.random_range(1..=2))
            .map(|_| {
                (0..self.rng.random_range(2..=8))
                    .map(|_| std::array::from_fn(|_| self.rng.random_bool(0.5)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let values = partitions
            .iter()
            .enumerate()
            .flat_map(|(k, rows)| {
                rows.iter().enumerate().map(move |(seq, [a, b, c])| {
                    format!("({}, {}, {a}, {b}, {c})", k + 1, seq + 1)
                })
            })
            .collect::<Vec<_>>()
            .join(",\n    ");
        self.generated_input_limit =
            Some(partitions.iter().map(Vec::len).sum::<usize>() as u32);
        let partition_by = "PARTITION BY k";
        let measures = "MATCH_NUMBER() AS m_match,\n    CLASSIFIER() AS m_class";
        let rows_per_match = "ALL ROWS PER MATCH SHOW EMPTY MATCHES";
        let skip_strategy = "AFTER MATCH SKIP PAST LAST ROW";
        self.query_metadata = Some(QueryMetadata::from_generation(QueryMetadataInput {
            precedence_mode: true,
            trino_compatible: self.trino_compatible,
            boundary_stress_input: false,
            restart_heavy_input: false,
            rows_per_match,
            skip_strategy,
            partition_by,
            measures,
            defines: &defines,
            decimal_type_surface: false,
            date_type_surface: false,
            text_type_surface: false,
            pattern_metadata: self.pattern_metadata.as_ref(),
        }));

        let query = format!(
            r#"WITH input(k, seq, a, b, c) AS (
  VALUES
    {values}
)
SELECT k, seq, m_match, m_class
FROM input
MATCH_RECOGNIZE (
  {partition_by}
  ORDER BY seq
  MEASURES
    {measures}
  {rows_per_match}
  {skip_strategy}
  PATTERN ({pattern})
  DEFINE
    {defines}
)
ORDER BY k ASC NULLS LAST, seq ASC NULLS LAST, m_match ASC NULLS LAST, m_class ASC NULLS LAST"#,
        );
        self.precedence_case = Some(PrecedenceCase {
            pattern,
            partitions,
        });
        query
    }

    fn generate_normal_query(&mut self) -> String {
        let table = self.table_profile;
        let base_input_limit = normal_input_limit_for_seed(self.seed, self.profile);
        let mut input_limit = base_input_limit;
        let (mut partition_by, mut order_by) = self.generate_partition_and_order_by();
        let one_row_per_match = self.generate_one_row_per_match();
        let rows_per_match = self.generate_rows_per_match(one_row_per_match);
        let allow_exclusions = !rows_per_match.contains("WITH UNMATCHED ROWS")
            && !matches!(self.profile, FuzzProfile::TypeSurfaceHeavy);
        // Trino has no partition-end start. Omitted empty matches cannot expose
        // that difference; visible empty matches stay in local comparisons.
        let allow_empty_match = rows_per_match.contains("EMPTY MATCHES")
            && (!self.trino_compatible || rows_per_match.contains("OMIT EMPTY MATCHES"));
        let (pattern, metadata) =
            self.generate_pattern_with_options(allow_exclusions, allow_empty_match);
        self.pattern_metadata = Some(metadata);

        let skip_strategy = self.generate_after_match_skip();
        let restart_heavy = self.constrain_global_restart_query(
            &mut partition_by,
            &mut order_by,
            one_row_per_match,
            &skip_strategy,
        );
        let defines = self.generate_defines();
        if self.requires_repeated_history_input_cap() {
            input_limit = input_limit.min(PATH_HISTORY_INPUT_LIMIT);
        } else if restart_heavy
            || self.pattern_metadata.as_ref().is_some_and(|metadata| {
                let tags = metadata.feature_tags();
                tags.contains(&FeatureTag::EmptyMatch)
                    || tags.contains(&FeatureTag::CrossSymbolAggregate)
                    || (tags.contains(&FeatureTag::Permute)
                        && tags.contains(&FeatureTag::Repetition))
            })
        {
            input_limit = input_limit.min(RESTART_HEAVY_INPUT_LIMIT);
        }
        self.generated_input_limit = Some(input_limit);
        let measures = self.generate_measures(one_row_per_match);
        let selected_columns =
            self.generate_output_columns(one_row_per_match, &measures.aliases);
        let output_order_by = self.order_by_clause(&selected_columns);
        let restart_heavy_input = input_limit < base_input_limit;
        self.query_metadata = Some(QueryMetadata::from_generation(QueryMetadataInput {
            precedence_mode: false,
            trino_compatible: self.trino_compatible,
            boundary_stress_input: self.uses_boundary_stress_input(),
            restart_heavy_input,
            rows_per_match: &rows_per_match,
            skip_strategy: &skip_strategy,
            partition_by: &partition_by,
            measures: &measures.sql,
            defines: &defines,
            decimal_type_surface: self
                .contains_column_kind_reference(&measures.sql, ColumnKind::Decimal)
                || self.contains_column_kind_reference(&defines, ColumnKind::Decimal),
            date_type_surface: self
                .contains_column_kind_reference(&measures.sql, ColumnKind::Date)
                || self.contains_column_kind_reference(&defines, ColumnKind::Date),
            text_type_surface: self
                .contains_column_kind_reference(&measures.sql, ColumnKind::Text)
                || self.contains_column_kind_reference(&defines, ColumnKind::Text),
            pattern_metadata: self.pattern_metadata.as_ref(),
        }));

        let partition_clause = if partition_by.is_empty() {
            String::new()
        } else {
            format!("  {partition_by}\n")
        };

        format!(
            r#"WITH input AS (
  SELECT * FROM {table_name}
  ORDER BY {input_key}, {input_sequence}
  LIMIT {input_limit}
)
SELECT {output_columns}
FROM input
MATCH_RECOGNIZE (
{partition_clause}  {order_by}
  MEASURES
    {measures}
  {rows_per_match}
  {skip_strategy}
  PATTERN ({pattern})
  DEFINE
    {defines}
)
{output_order_by}
LIMIT 10"#,
            table_name = table.name,
            input_key = table.order_columns[0],
            input_sequence = table.order_columns[1],
            input_limit = input_limit,
            output_columns = selected_columns.join(", "),
            measures = measures.sql,
            defines = defines,
        )
    }

    fn generate_one_row_per_match(&mut self) -> bool {
        match self.profile {
            FuzzProfile::EmptyHeavy
            | FuzzProfile::SkipHeavy
            | FuzzProfile::ExclusionHeavy => self.rng.random_bool(0.25),
            FuzzProfile::DeferredHeavy => self.rng.random_bool(0.55),
            FuzzProfile::PathHistoryHeavy => self.rng.random_bool(0.35),
            FuzzProfile::TypeSurfaceHeavy => self.rng.random_bool(0.35),
            FuzzProfile::MetadataHeavy => false,
            FuzzProfile::OptimizerHeavy => self.rng.random_bool(0.35),
            FuzzProfile::Balanced | FuzzProfile::BoundaryHeavy => {
                self.rng.random_bool(0.45)
            }
        }
    }

    /// Generate PARTITION BY and ORDER BY clauses.
    ///
    /// The generated clauses keep partition and order columns disjoint and
    /// ensure the current table's stable ordering columns appear in one of the
    /// two clauses.
    pub fn generate_partition_and_order_by(&mut self) -> (String, String) {
        let table = self.table_profile;
        let key = table.order_columns[0];
        let sequence = table.order_columns[1];
        let partition_col = self.pick_non_order_partition_column();
        let second_partition_col = self.pick_partition_column_except(partition_col);
        let extra_order_col = self.pick_extra_order_column();

        match self.rng.random_range(0..5) {
            0 => (
                format!("PARTITION BY {key}"),
                self.order_by_clause(&[sequence]),
            ),
            1 => (String::new(), self.order_by_clause(&[key, sequence])),
            2 => (
                format!("PARTITION BY {partition_col}"),
                self.order_by_clause(&[key, sequence]),
            ),
            3 => (
                format!("PARTITION BY {key}"),
                self.order_by_clause(&[sequence, extra_order_col]),
            ),
            _ => (
                format!("PARTITION BY {partition_col}, {second_partition_col}"),
                self.order_by_clause(&[key, sequence]),
            ),
        }
    }

    fn constrain_global_restart_query(
        &self,
        partition_by: &mut String,
        order_by: &mut String,
        one_row_per_match: bool,
        skip_strategy: &str,
    ) -> bool {
        let restart_heavy =
            self.is_restart_heavy_all_rows_query(one_row_per_match, skip_strategy);
        if !restart_heavy || !partition_by.is_empty() {
            return restart_heavy;
        }

        let table = self.table_profile;
        partition_by.push_str("PARTITION BY ");
        partition_by.push_str(table.order_columns[0]);
        order_by.clear();
        order_by.push_str("ORDER BY ");
        order_by.push_str(table.order_columns[1]);
        order_by.push_str(" ASC NULLS LAST");
        restart_heavy
    }

    fn is_restart_heavy_all_rows_query(
        &self,
        one_row_per_match: bool,
        skip_strategy: &str,
    ) -> bool {
        !one_row_per_match
            && skip_strategy == "AFTER MATCH SKIP TO NEXT ROW"
            && self.pattern_metadata.as_ref().is_some_and(|metadata| {
                metadata.feature_tags().contains(&FeatureTag::Repetition)
            })
    }

    fn requires_repeated_history_input_cap(&self) -> bool {
        self.pattern_metadata.as_ref().is_some_and(|metadata| {
            let tags = metadata.feature_tags();
            tags.contains(&FeatureTag::CrossSymbolAggregate)
                && tags.contains(&FeatureTag::Repetition)
        })
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    #[test]
    fn normal_mode_regularly_crosses_input_batch_boundaries() {
        let expected = [
            32_769, 2_000, 2_000, 2_000, 2_000, 16_385, 2_000, 2_000, 2_000, 2_000,
            8_193, 2_000, 2_000, 2_000, 2_000, 2_000,
        ];
        for (seed, limit) in expected.into_iter().enumerate() {
            assert_eq!(
                normal_input_limit_for_seed(seed as u64, FuzzProfile::Balanced),
                limit
            );
            assert_eq!(
                normal_input_limit_for_seed(seed as u64 + 16, FuzzProfile::Balanced),
                limit
            );
        }
        for (seed, limit) in [(0, 8_193), (1, 16_385), (2, 32_769), (3, 8_193)] {
            assert_eq!(
                normal_input_limit_for_seed(seed, FuzzProfile::BoundaryHeavy),
                limit
            );
        }
        assert_eq!(
            normal_input_limit_for_seed(0, FuzzProfile::PathHistoryHeavy),
            64
        );
        assert_eq!(
            normal_input_limit_for_seed(10, FuzzProfile::PathHistoryHeavy),
            64
        );
    }
    #[test]
    fn tpcds_mode_generates_registered_fact_table_queries() {
        assert_eq!(data_shape::table_profiles(TpcDataset::Tpcds).len(), 6);
        for (profile, name, key, sequence) in
            data_shape::table_profiles(TpcDataset::Tpcds)
                .iter()
                .zip([
                    ("store_sales", "ss_ticket_number", "ss_item_sk"),
                    ("catalog_sales", "cs_order_number", "cs_item_sk"),
                    ("web_sales", "ws_order_number", "ws_item_sk"),
                    ("store_returns", "sr_ticket_number", "sr_item_sk"),
                    ("catalog_returns", "cr_order_number", "cr_item_sk"),
                    ("web_returns", "wr_order_number", "wr_item_sk"),
                ])
                .map(|(profile, (name, key, sequence))| (profile, name, key, sequence))
        {
            assert_eq!(
                (profile.name, profile.order_columns),
                (name, [key, sequence])
            );
            let mut generator =
                QueryGenerator::new_for_dataset(0, false, TpcDataset::Tpcds);
            generator.table_profile = profile;
            let query = generator.generate_normal_query();
            assert!(query.contains(&format!("FROM {name}")));
            assert!(query.contains(&format!("ORDER BY {key}, {sequence}")));
            assert!(!query.contains("lineitem") && !query.contains("l_orderkey"));
        }
        let mut selected = QueryGenerator::new_for_dataset(0, false, TpcDataset::Tpcds);
        let query = selected.generate_query();
        assert!(query.contains(&format!("FROM {}", selected.table_name())));
    }
    #[test]
    fn restart_rewriting_preserves_nonrestart_and_already_partitioned_inputs() {
        let input_order =
            "ORDER BY l_orderkey DESC NULLS FIRST, l_linenumber ASC NULLS LAST";
        let replacement_order = "ORDER BY l_linenumber ASC NULLS LAST";
        for (
            partition,
            one_row,
            skip_next,
            repetition,
            expected_partition,
            expected_order,
            heavy,
        ) in [
            (
                "",
                false,
                true,
                true,
                "PARTITION BY l_orderkey",
                replacement_order,
                true,
            ),
            (
                "PARTITION BY l_suppkey",
                false,
                true,
                true,
                "PARTITION BY l_suppkey",
                input_order,
                true,
            ),
            ("", true, true, true, "", input_order, false),
            ("", false, false, true, "", input_order, false),
            ("", false, true, false, "", input_order, false),
        ] {
            let mut generator = QueryGenerator::new(0);
            generator.pattern_metadata = Some(PatternMetadata {
                symbols: vec!['A', 'B'],
                safe_skip_symbols: vec!['B'],
                feature_tags: if repetition {
                    vec![FeatureTag::Repetition]
                } else {
                    vec![]
                },
            });
            let mut partition = partition.to_owned();
            let mut order = input_order.to_owned();
            let skip = if skip_next {
                "AFTER MATCH SKIP TO NEXT ROW"
            } else {
                "AFTER MATCH SKIP PAST LAST ROW"
            };
            let restart_heavy = generator.constrain_global_restart_query(
                &mut partition,
                &mut order,
                one_row,
                skip,
            );
            assert_eq!(restart_heavy, heavy);
            assert_eq!(
                (partition.as_str(), order.as_str()),
                (expected_partition, expected_order)
            );
        }
    }
    #[test]
    fn repeated_history_cap_requires_both_cross_symbol_state_and_repetition() {
        for (tags, expected) in [
            (vec![], false),
            (vec![FeatureTag::CrossSymbolAggregate], false),
            (vec![FeatureTag::Repetition], false),
            (
                vec![FeatureTag::CrossSymbolAggregate, FeatureTag::Repetition],
                true,
            ),
        ] {
            let mut generator = QueryGenerator::new(0);
            generator.pattern_metadata = Some(PatternMetadata {
                symbols: vec!['A', 'B'],
                safe_skip_symbols: vec![],
                feature_tags: tags,
            });
            assert_eq!(generator.requires_repeated_history_input_cap(), expected);
        }
    }

    #[test]
    fn safe_skip_candidates_must_follow_a_mandatory_prefix() {
        let generator = QueryGenerator::new(0);
        let element = |pattern, symbols, mandatory, safe_skip_candidate| ElementInfo {
            pattern,
            symbols,
            mandatory,
            safe_skip_candidate,
        };
        let a = element(named_pattern('A'), vec!['A'], true, true);
        let b = element(named_pattern('B'), vec!['B'], true, true);
        assert_eq!(generator.safe_skip_symbols(&[a.clone(), b.clone()]), ['B']);
        let optional_b = element(
            Pattern::Repetition(
                Box::new(named_pattern('B')),
                RepetitionQuantifier::ZeroOrMore,
            ),
            vec!['B'],
            false,
            true,
        );
        assert!(
            generator
                .safe_skip_symbols(&[optional_b, a.clone(), b])
                .is_empty()
        );
        let ambiguous = element(
            Pattern::Alternation(vec![
                named_pattern('B'),
                Pattern::Concat(vec![named_pattern('B'), named_pattern('B')]),
            ]),
            vec!['B'],
            true,
            false,
        );
        assert!(generator.safe_skip_symbols(&[a, ambiguous]).is_empty());
    }
}
