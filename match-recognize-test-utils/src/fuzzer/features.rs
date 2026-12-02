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

//! Generated-pattern and complete-query feature metadata.

use std::{collections::BTreeSet, fmt};

use datafusion_match_recognize::planning::{Pattern, Symbol};

use super::generated::PATTERN_SYMBOLS;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FeatureTag {
    /// Pattern contains `^` or `$`.
    Anchor,
    /// Pattern contains alternation.
    Alternation,
    /// DEFINE contains an aggregate over another pattern symbol.
    CrossSymbolAggregate,
    /// Pattern can match without consuming input rows.
    EmptyMatch,
    /// Pattern contains an exclusion.
    Exclusion,
    /// Pattern contains a grouped sub-pattern.
    Group,
    /// A quantifier encloses another quantifier, including through a group.
    NestedQuantifier,
    /// An alternation has a branch that can consume no rows.
    NullableAlternative,
    /// Pattern contains `PERMUTE`.
    Permute,
    /// Pattern contains a quantifier.
    Repetition,
}

macro_rules! query_feature_tags {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum QueryFeatureTag {
            $($variant),+
        }

        impl QueryFeatureTag {
            pub const ALL: [Self; [$(QueryFeatureTag::$variant),+].len()] = [$(Self::$variant),+];

            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }
        }
    };
}

query_feature_tags! {
    AggregateDefine => "aggregate-define",
    AggregateMeasure => "aggregate-measure",
    AllRowsPerMatch => "all-rows",
    BoundaryInput => "boundary-input",
    ClassifierMeasure => "classifier-measure",
    CrossSymbolAggregateDefine => "cross-symbol-aggregate-define",
    EmptyMatch => "empty-match",
    ExcludedMeasure => "excluded-measure",
    Exclusion => "exclusion",
    MatchSequenceNumberMeasure => "match-sequence-number-measure",
    NavigationDefine => "navigation-define",
    NavigationMeasure => "navigation-measure",
    NoPartition => "no-partition",
    OmitEmptyMatches => "omit-empty-matches",
    OneRowPerMatch => "one-row",
    OptimizerSensitivePattern => "optimizer-sensitive-pattern",
    PathHistoryReconstruction => "path-history-reconstruction",
    Partitioned => "partitioned",
    PatternAnchor => "pattern-anchor",
    PatternAlternation => "pattern-alternation",
    PatternGroup => "pattern-group",
    PatternNestedQuantifier => "pattern-nested-quantifier",
    PatternNullableAlternative => "pattern-nullable-alternative",
    PatternPermute => "pattern-permute",
    PatternRepetition => "pattern-repetition",
    PrecedenceMode => "precedence-mode",
    RestartHeavyInput => "restart-heavy-input",
    ShowEmptyMatches => "show-empty-matches",
    SkipPastLast => "skip-past-last",
    SkipToFirst => "skip-to-first",
    SkipToLast => "skip-to-last",
    SkipToNext => "skip-to-next",
    StatefulAggregateDefine => "stateful-aggregate-define",
    DecimalTypeSurface => "decimal-type-surface",
    DateTypeSurface => "date-type-surface",
    TextTypeSurface => "text-type-surface",
    TrinoCompatible => "trino-compatible",
    WithUnmatchedRows => "with-unmatched-rows",
}

impl QueryFeatureTag {
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|feature| feature.name() == name)
    }
}

impl fmt::Display for QueryFeatureTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Metadata about the most recently generated full query.
#[derive(Debug, Clone)]
pub struct QueryMetadata {
    pub(super) feature_tags: Vec<QueryFeatureTag>,
}

impl QueryMetadata {
    /// Returns feature tags present in the generated query.
    pub fn feature_tags(&self) -> &[QueryFeatureTag] {
        &self.feature_tags
    }
}

/// Metadata about a generated pattern.
#[derive(Debug, Clone)]
pub struct PatternMetadata {
    /// Named symbols that appear in the pattern, sorted for stable generation.
    pub(super) symbols: Vec<char>,
    /// Symbols that are safe for `AFTER MATCH SKIP TO FIRST/LAST`.
    pub(super) safe_skip_symbols: Vec<char>,
    /// Pattern features observed while building the AST.
    pub(super) feature_tags: Vec<FeatureTag>,
}

impl PatternMetadata {
    /// Derive structural coverage and symbol names from the final AST.
    pub(super) fn from_pattern(pattern: &Pattern, safe_skip_symbols: Vec<char>) -> Self {
        let mut feature_tags = Vec::new();
        let mut symbols = BTreeSet::new();
        pattern_features(pattern, false, &mut feature_tags, &mut symbols);
        if pattern.structural_info().can_match_empty() {
            push_tag(&mut feature_tags, FeatureTag::EmptyMatch);
        }
        Self {
            symbols: symbols.into_iter().collect(),
            safe_skip_symbols,
            feature_tags,
        }
    }

    /// Returns named symbols that appear in the pattern.
    pub fn symbols(&self) -> &[char] {
        &self.symbols
    }

    /// Returns symbols that are safe to use in `AFTER MATCH SKIP TO FIRST/LAST`.
    pub fn get_safe_skip_symbols(&self) -> &[char] {
        &self.safe_skip_symbols
    }

    /// Returns structural feature tags present in the generated pattern.
    pub fn feature_tags(&self) -> &[FeatureTag] {
        &self.feature_tags
    }
}

fn pattern_features(
    pattern: &Pattern,
    repeated: bool,
    tags: &mut Vec<FeatureTag>,
    symbols: &mut BTreeSet<char>,
) {
    match pattern {
        Pattern::Symbol(symbol) | Pattern::Exclude(symbol) => {
            if matches!(pattern, Pattern::Exclude(_)) {
                push_tag(tags, FeatureTag::Exclusion);
            }
            match symbol {
                Symbol::Named(name) => {
                    symbols.extend(name.chars());
                }
                Symbol::Start | Symbol::End => push_tag(tags, FeatureTag::Anchor),
            }
        }
        Pattern::Permute(items) => {
            push_tag(tags, FeatureTag::Permute);
            for symbol in items {
                pattern_features(
                    &Pattern::Symbol(symbol.clone()),
                    repeated,
                    tags,
                    symbols,
                );
            }
        }
        Pattern::Group(inner) => {
            push_tag(tags, FeatureTag::Group);
            pattern_features(inner, repeated, tags, symbols);
        }
        Pattern::Repetition(inner, _) => {
            push_tag(tags, FeatureTag::Repetition);
            if repeated {
                push_tag(tags, FeatureTag::NestedQuantifier);
            }
            pattern_features(inner, true, tags, symbols);
        }
        Pattern::Concat(parts) | Pattern::Alternation(parts) => {
            if matches!(pattern, Pattern::Alternation(_)) {
                push_tag(tags, FeatureTag::Alternation);
                if parts
                    .iter()
                    .any(|part| part.structural_info().can_match_empty())
                {
                    push_tag(tags, FeatureTag::NullableAlternative);
                }
            }
            for part in parts {
                pattern_features(part, repeated, tags, symbols);
            }
        }
    }
}

pub(super) fn push_tag(tags: &mut Vec<FeatureTag>, tag: FeatureTag) {
    if !tags.contains(&tag) {
        tags.push(tag);
    }
}

/// Clause and pattern details used to derive complete-query feature tags.
pub(super) struct QueryMetadataInput<'a> {
    pub(super) precedence_mode: bool,
    pub(super) trino_compatible: bool,
    pub(super) boundary_stress_input: bool,
    pub(super) restart_heavy_input: bool,
    pub(super) rows_per_match: &'a str,
    pub(super) skip_strategy: &'a str,
    pub(super) partition_by: &'a str,
    pub(super) measures: &'a str,
    pub(super) defines: &'a str,
    pub(super) decimal_type_surface: bool,
    pub(super) date_type_surface: bool,
    pub(super) text_type_surface: bool,
    pub(super) pattern_metadata: Option<&'a PatternMetadata>,
}

impl QueryMetadata {
    pub(super) fn from_generation(input: QueryMetadataInput<'_>) -> Self {
        let mut tags = Vec::new();

        if input.precedence_mode {
            tags.push(QueryFeatureTag::PrecedenceMode);
        }
        if input.trino_compatible {
            tags.push(QueryFeatureTag::TrinoCompatible);
        }
        if input.boundary_stress_input {
            tags.push(QueryFeatureTag::BoundaryInput);
        }
        if input.restart_heavy_input {
            tags.push(QueryFeatureTag::RestartHeavyInput);
        }

        if input.rows_per_match.starts_with("ONE ROW PER MATCH") {
            tags.push(QueryFeatureTag::OneRowPerMatch);
        } else {
            tags.push(QueryFeatureTag::AllRowsPerMatch);
            if input.rows_per_match.contains("WITH UNMATCHED ROWS") {
                tags.push(QueryFeatureTag::WithUnmatchedRows);
            }
            if input.rows_per_match.contains("SHOW EMPTY MATCHES") {
                tags.push(QueryFeatureTag::ShowEmptyMatches);
            }
            if input.rows_per_match.contains("OMIT EMPTY MATCHES") {
                tags.push(QueryFeatureTag::OmitEmptyMatches);
            }
        }

        if input.partition_by.is_empty() {
            tags.push(QueryFeatureTag::NoPartition);
        } else {
            tags.push(QueryFeatureTag::Partitioned);
        }

        if input.skip_strategy.contains("PAST LAST ROW") {
            tags.push(QueryFeatureTag::SkipPastLast);
        } else if input.skip_strategy.contains("TO NEXT ROW") {
            tags.push(QueryFeatureTag::SkipToNext);
        } else if input.skip_strategy.contains("TO FIRST") {
            tags.push(QueryFeatureTag::SkipToFirst);
        } else if input.skip_strategy.contains("TO LAST") {
            tags.push(QueryFeatureTag::SkipToLast);
        }

        if input.measures.contains("CLASSIFIER()") {
            tags.push(QueryFeatureTag::ClassifierMeasure);
        }
        if input.measures.contains("MATCH_SEQUENCE_NUMBER()") {
            tags.push(QueryFeatureTag::MatchSequenceNumberMeasure);
        }
        if input.measures.contains("EXCLUDED()") {
            tags.push(QueryFeatureTag::ExcludedMeasure);
        }
        if has_symbol_measure_aggregate(input.measures) {
            tags.push(QueryFeatureTag::AggregateMeasure);
        }
        if contains_any(input.measures, &["PREV(", "NEXT("]) {
            tags.push(QueryFeatureTag::NavigationMeasure);
        }
        if input.decimal_type_surface {
            tags.push(QueryFeatureTag::DecimalTypeSurface);
        }
        if input.date_type_surface {
            tags.push(QueryFeatureTag::DateTypeSurface);
        }
        if input.text_type_surface {
            tags.push(QueryFeatureTag::TextTypeSurface);
        }
        if contains_any(
            input.defines,
            &["COUNT(", "SUM(", "AVG(", "MIN(", "MAX(", "FIRST(", "LAST("],
        ) {
            tags.push(QueryFeatureTag::AggregateDefine);
        }
        if has_stateful_aggregate_define(input.defines) {
            tags.push(QueryFeatureTag::StatefulAggregateDefine);
        }
        if contains_any(input.defines, &["PREV(", "NEXT("]) {
            tags.push(QueryFeatureTag::NavigationDefine);
        }

        let mut path_history_shape = false;
        if let Some(metadata) = input.pattern_metadata {
            let pattern_tags = metadata.feature_tags();
            path_history_shape = pattern_tags.contains(&FeatureTag::Repetition)
                && (pattern_tags.contains(&FeatureTag::Alternation)
                    || pattern_tags.contains(&FeatureTag::Group)
                    || pattern_tags.contains(&FeatureTag::Permute));
            let optimizer_sensitive = pattern_tags.iter().any(|tag| {
                matches!(
                    tag,
                    FeatureTag::Alternation
                        | FeatureTag::Group
                        | FeatureTag::Permute
                        | FeatureTag::Repetition
                )
            });
            tags.extend(pattern_tags.iter().map(|feature| match feature {
                FeatureTag::Anchor => QueryFeatureTag::PatternAnchor,
                FeatureTag::Alternation => QueryFeatureTag::PatternAlternation,
                FeatureTag::CrossSymbolAggregate => {
                    QueryFeatureTag::CrossSymbolAggregateDefine
                }
                FeatureTag::EmptyMatch => QueryFeatureTag::EmptyMatch,
                FeatureTag::Exclusion => QueryFeatureTag::Exclusion,
                FeatureTag::Group => QueryFeatureTag::PatternGroup,
                FeatureTag::NestedQuantifier => QueryFeatureTag::PatternNestedQuantifier,
                FeatureTag::NullableAlternative => {
                    QueryFeatureTag::PatternNullableAlternative
                }
                FeatureTag::Permute => QueryFeatureTag::PatternPermute,
                FeatureTag::Repetition => QueryFeatureTag::PatternRepetition,
            }));
            if optimizer_sensitive {
                tags.push(QueryFeatureTag::OptimizerSensitivePattern);
            }
        }

        if path_history_shape
            && tags.contains(&QueryFeatureTag::CrossSymbolAggregateDefine)
            && (tags.contains(&QueryFeatureTag::AllRowsPerMatch)
                || tags.contains(&QueryFeatureTag::AggregateMeasure)
                || tags.contains(&QueryFeatureTag::ClassifierMeasure)
                || tags.contains(&QueryFeatureTag::NavigationMeasure))
        {
            tags.push(QueryFeatureTag::PathHistoryReconstruction);
        }

        QueryMetadata { feature_tags: tags }
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn has_symbol_measure_aggregate(measures: &str) -> bool {
    contains_any(measures, &["SUM(", "AVG(", "MIN(", "MAX("])
        || PATTERN_SYMBOLS.iter().any(|symbol| {
            measures.contains(&format!("COUNT({symbol}.*)"))
                || measures.contains(&format!("FIRST({symbol}."))
                || measures.contains(&format!("LAST({symbol}."))
        })
}

fn has_stateful_aggregate_define(defines: &str) -> bool {
    if contains_any(defines, &["COUNT(DISTINCT", " FILTER (WHERE "]) {
        return true;
    }
    PATTERN_SYMBOLS.iter().any(|symbol| {
        let count_prefix = format!("COUNT({symbol}.");
        defines.contains(&format!("SUM({symbol}."))
            || defines.contains(&format!("AVG({symbol}."))
            || defines
                .split(count_prefix.as_str())
                .skip(1)
                .filter_map(|count| count.split_once(')'))
                .any(|(argument, comparison)| {
                    // The grammar also emits the tautology COUNT(symbol.*) >= 0.
                    argument != "*"
                        || [" >= 2", " > 1", " = 0"]
                            .into_iter()
                            .any(|prefix| comparison.starts_with(prefix))
                })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stateful_aggregate_tags_follow_the_generated_count_comparison() {
        for (defines, stateful) in [
            ("A AS COUNT(A.*) >= 0", false),
            ("A AS (COUNT(A.*) >= 0) AND (l_linenumber >= 2)", false),
            ("A AS (COUNT(A.*) >= 0),\n    B AS COUNT(A.*) >= 2", true),
            ("A AS COUNT(A.*) > 1", true),
            ("D AS (TRUE) AND (COUNT(D.*) = 0)", true),
            ("B AS COUNT(A.x) >= 1", true),
            ("B AS COUNT(DISTINCT A.x) >= 1", true),
            ("B AS SUM(A.x) FILTER (WHERE A.x >= 1) >= 1", true),
            ("B AS AVG(A.x) >= 1", true),
        ] {
            assert_eq!(
                has_stateful_aggregate_define(defines),
                stateful,
                "{defines}"
            );
        }
    }

    #[test]
    fn query_metadata_derives_clause_and_pattern_features() {
        let pattern = PatternMetadata {
            symbols: vec!['A', 'B'],
            safe_skip_symbols: vec!['A'],
            feature_tags: vec![
                FeatureTag::Alternation,
                FeatureTag::CrossSymbolAggregate,
                FeatureTag::Repetition,
            ],
        };
        let build = |pattern: &PatternMetadata, rows_per_match: &str, measures: &str| {
            QueryMetadata::from_generation(QueryMetadataInput {
                precedence_mode: false,
                trino_compatible: true,
                boundary_stress_input: true,
                restart_heavy_input: false,
                rows_per_match,
                skip_strategy: "AFTER MATCH SKIP TO NEXT ROW",
                partition_by: "",
                measures,
                defines: "B AS COUNT(A.x) >= 2",
                decimal_type_surface: true,
                date_type_surface: false,
                text_type_surface: false,
                pattern_metadata: Some(pattern),
            })
        };
        let all_rows = "ALL ROWS PER MATCH";
        let history_measures = "SUM(A.x), PREV(A.x), CLASSIFIER()";
        let metadata = build(&pattern, all_rows, history_measures);

        assert_eq!(
            metadata
                .feature_tags()
                .iter()
                .copied()
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([
                QueryFeatureTag::TrinoCompatible,
                QueryFeatureTag::BoundaryInput,
                QueryFeatureTag::AllRowsPerMatch,
                QueryFeatureTag::NoPartition,
                QueryFeatureTag::SkipToNext,
                QueryFeatureTag::ClassifierMeasure,
                QueryFeatureTag::AggregateMeasure,
                QueryFeatureTag::NavigationMeasure,
                QueryFeatureTag::DecimalTypeSurface,
                QueryFeatureTag::AggregateDefine,
                QueryFeatureTag::StatefulAggregateDefine,
                QueryFeatureTag::PatternAlternation,
                QueryFeatureTag::CrossSymbolAggregateDefine,
                QueryFeatureTag::PatternRepetition,
                QueryFeatureTag::OptimizerSensitivePattern,
                QueryFeatureTag::PathHistoryReconstruction,
            ])
        );

        let baseline_output = build(&pattern, "ONE ROW PER MATCH", "FIRST(x), COUNT(*)");
        assert!(
            !baseline_output
                .feature_tags()
                .contains(&QueryFeatureTag::PathHistoryReconstruction)
        );

        // Each pattern ingredient is necessary for the compound path-history tag.
        for (removed, absent) in [
            (
                FeatureTag::Alternation,
                vec![
                    QueryFeatureTag::PatternAlternation,
                    QueryFeatureTag::PathHistoryReconstruction,
                ],
            ),
            (
                FeatureTag::CrossSymbolAggregate,
                vec![
                    QueryFeatureTag::CrossSymbolAggregateDefine,
                    QueryFeatureTag::PathHistoryReconstruction,
                ],
            ),
            (
                FeatureTag::Repetition,
                vec![
                    QueryFeatureTag::PatternRepetition,
                    QueryFeatureTag::PathHistoryReconstruction,
                ],
            ),
        ] {
            let mut reduced = pattern.clone();
            reduced.feature_tags.retain(|tag| *tag != removed);
            let actual = build(&reduced, all_rows, history_measures)
                .feature_tags()
                .iter()
                .copied()
                .collect::<BTreeSet<_>>();
            let mut expected = metadata
                .feature_tags()
                .iter()
                .copied()
                .collect::<BTreeSet<_>>();
            for tag in absent {
                expected.remove(&tag);
            }
            assert_eq!(actual, expected);
        }
    }
}
