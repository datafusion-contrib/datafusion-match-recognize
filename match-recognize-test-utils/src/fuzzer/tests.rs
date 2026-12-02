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

//! Unit tests for MATCH_RECOGNIZE fuzz query generation.

use std::collections::BTreeSet;

use regex::Regex;

use super::{FeatureTag, FuzzProfile, QueryFeatureTag, QueryGenerator};
use crate::tpc_data::TpcDataset;

#[test]
fn generated_queries_are_deterministic_for_seed_and_mode() {
    for (precedence, trino, profile) in [
        (false, false, FuzzProfile::Balanced),
        (true, false, FuzzProfile::Balanced),
        (false, true, FuzzProfile::Balanced),
        (false, false, FuzzProfile::BoundaryHeavy),
    ] {
        let generate = || {
            QueryGenerator::new_with_mode(42, precedence)
                .with_trino_compatibility(trino)
                .with_profile(profile)
                .generate_query()
        };
        assert_eq!(generate(), generate());
    }
    assert_ne!(
        QueryGenerator::new(42).generate_query(),
        QueryGenerator::new_with_mode(42, true).generate_query()
    );
}

#[test]
fn query_metadata_tracks_generated_query_features() {
    let aggregate_measure = Regex::new(
        r"(COUNT\([A-Z]\.\*\)|(?:FIRST|LAST|MAX|MIN)\([A-Z]\.|(?:AVG|SUM)\((?:[A-Z]\.|CAST\([A-Z]\.))",
    )
    .unwrap();

    // Omit-empty, one-row, unmatched, PERMUTE, global and show-empty witnesses.
    for seed in [0, 1, 3, 6, 10, 13] {
        let mut generator = QueryGenerator::new(seed);
        let query = generator.generate_query();
        let features = generator.query_metadata.as_ref().unwrap().feature_tags();
        let has = |feature| features.contains(&feature);

        assert_eq!(
            has(QueryFeatureTag::AllRowsPerMatch),
            query.contains("ALL ROWS PER MATCH"),
            "all-rows tag mismatch:\n{query}"
        );
        assert_eq!(
            has(QueryFeatureTag::OneRowPerMatch),
            query.contains("ONE ROW PER MATCH"),
            "one-row tag mismatch:\n{query}"
        );
        assert_eq!(
            has(QueryFeatureTag::ShowEmptyMatches),
            query.contains("SHOW EMPTY MATCHES"),
            "show-empty tag mismatch:\n{query}"
        );
        assert_eq!(
            has(QueryFeatureTag::OmitEmptyMatches),
            query.contains("OMIT EMPTY MATCHES"),
            "omit-empty tag mismatch:\n{query}"
        );
        assert_eq!(
            has(QueryFeatureTag::Exclusion),
            query.contains("{-"),
            "exclusion tag mismatch:\n{query}"
        );
        assert_eq!(
            has(QueryFeatureTag::NoPartition),
            !query.contains("\n  PARTITION BY "),
            "no-partition tag mismatch:\n{query}"
        );
        assert_eq!(
            has(QueryFeatureTag::AggregateMeasure),
            aggregate_measure.is_match(measures_section(&query)),
            "aggregate-measure tag mismatch:\n{query}"
        );
    }
}

#[test]
fn boundary_profile_prefers_batch_crossing_input_limits() {
    // These seeds exercise one capped and one uncapped query.
    for (seed, expected) in [(0, 1_024), (7, 16_385)] {
        let mut generator =
            QueryGenerator::new(seed).with_profile(FuzzProfile::BoundaryHeavy);
        let query = generator.generate_query();
        assert_eq!(generator.generated_input_limit(), expected);
        assert_eq!(input_limit_from_query(&query), expected);
    }
}

#[test]
fn generated_queries_have_required_match_recognize_clauses() {
    for seed in [0, 1] {
        let query = QueryGenerator::new(seed).generate_query();
        assert!(query.contains("MATCH_RECOGNIZE (") && query.contains("\n  DEFINE\n"));
        assert_eq!(
            datafusion::sql::parser::DFParser::parse_sql(&query)
                .unwrap()
                .len(),
            1
        );
    }
}

#[test]
fn output_order_by_uses_selected_columns_and_explicit_desc_nulls() {
    for seed in [0, 1] {
        let query = QueryGenerator::new(seed).generate_query();
        let selected = selected_columns(&query);
        let order = output_order_by_clause(&query);
        assert!(order.contains(" DESC NULLS "), "DESC witness: {query}");
        for clause in order.split(", ") {
            assert!(selected.contains(&clause.split_whitespace().next().unwrap()));
        }
        assert_desc_has_explicit_nulls(order, &query);
    }
}

#[test]
fn exclusions_are_not_generated_with_unmatched_rows() {
    let query = QueryGenerator::new(3).generate_query();
    assert!(query.contains("ALL ROWS PER MATCH WITH UNMATCHED ROWS"));
    assert!(!query.contains("{-"));
    let supported = QueryGenerator::new(0)
        .with_profile(FuzzProfile::ExclusionHeavy)
        .generate_query();
    assert!(supported.contains("{-"));
    assert!(!supported.contains("WITH UNMATCHED ROWS"));
}

#[test]
fn restart_heavy_all_rows_queries_are_partitioned() {
    let mut generator = QueryGenerator::new(0)
        .with_profile(FuzzProfile::SkipHeavy)
        .with_trino_compatibility(true);
    let query = generator.generate_query();
    assert!(
        query.contains("ALL ROWS PER MATCH")
            && query.contains("AFTER MATCH SKIP TO NEXT ROW")
    );
    assert!(pattern_has_repetition(pattern_clause(&query)));
    assert!(query.contains("\n  PARTITION BY "));
    assert_eq!(input_limit_from_query(&query), 1_024);
}

#[test]
fn partition_and_order_by_generation_preserves_required_order_keys() {
    for seed in [0, 1, 2, 3, 16] {
        let mut generator = QueryGenerator::new(seed);
        let (partition, order) = generator.generate_partition_and_order_by();
        let keys = partition_columns(&partition);
        let ordering = order_columns(&order);
        assert!(keys.iter().all(|key| !ordering.contains(key)));
        for required in ["l_orderkey", "l_linenumber"] {
            assert!(keys.contains(&required) || ordering.contains(&required));
        }
        assert_desc_has_explicit_nulls(order.strip_prefix("ORDER BY ").unwrap(), &order);
    }
}

#[test]
fn pattern_generation_covers_core_shapes_and_safe_skip_metadata() {
    for seed in [400, 401, 402, 403] {
        let mut generator = QueryGenerator::new(seed);
        let (pattern, metadata) = generator.generate_pattern(true);
        assert!(!pattern.is_empty());
        assert!(metadata.symbols().len() >= 2);
        assert_no_duplicate_permute_symbols(&pattern);

        for symbol in metadata.get_safe_skip_symbols() {
            assert!(
                metadata.symbols().contains(symbol),
                "safe skip symbol {symbol} must appear in metadata for {pattern}"
            );
            assert!(
                pattern.contains(*symbol),
                "safe skip symbol {symbol} must appear in pattern {pattern}"
            );
        }
    }
}

#[test]
fn normal_mode_generates_tractable_empty_match_queries() {
    for (seed, mode) in [(0, "OMIT EMPTY MATCHES"), (2, "SHOW EMPTY MATCHES")] {
        let query = QueryGenerator::new(seed)
            .with_profile(FuzzProfile::EmptyHeavy)
            .generate_query();
        assert!(query.contains(mode));
        assert!(pattern_can_match_empty(pattern_clause(&query)));
        assert_eq!(
            input_limit_from_query(&query),
            if seed == 2 { 64 } else { 1_024 }
        );
    }
}

#[test]
fn trino_empty_patterns_use_omit_mode() {
    let mut generator = QueryGenerator::new(0)
        .with_profile(FuzzProfile::EmptyHeavy)
        .with_trino_compatibility(true);
    let query = generator.generate_query();
    assert!(
        generator
            .pattern_metadata
            .as_ref()
            .unwrap()
            .feature_tags()
            .contains(&FeatureTag::EmptyMatch)
    );
    assert!(pattern_can_match_empty(pattern_clause(&query)));
    assert!(query.contains("OMIT EMPTY MATCHES"));
    assert!(!query.contains("SHOW EMPTY MATCHES"));
}

#[test]
fn after_match_skip_uses_only_safe_symbols() {
    // Each seed chooses a different skip arm before any other RNG draws.
    for (seed, safe, expected) in [
        (3, true, "AFTER MATCH SKIP PAST LAST ROW"),
        (10, true, "AFTER MATCH SKIP TO NEXT ROW"),
        (14, true, "AFTER MATCH SKIP TO FIRST A"),
        (4, true, "AFTER MATCH SKIP TO LAST A"),
        (14, false, "AFTER MATCH SKIP PAST LAST ROW"),
        (4, false, "AFTER MATCH SKIP PAST LAST ROW"),
    ] {
        let mut generator = QueryGenerator::new(seed);
        generator.pattern_metadata = Some(super::PatternMetadata {
            symbols: vec!['A', 'B'],
            safe_skip_symbols: if safe { vec!['A'] } else { vec![] },
            feature_tags: vec![],
        });
        assert_eq!(generator.generate_after_match_skip(), expected);
    }
}

#[test]
fn permute_repetition_patterns_use_tractability_cap() {
    let mut generator = QueryGenerator::new(6);
    let query = generator.generate_query();
    let tags = generator.pattern_metadata.as_ref().unwrap().feature_tags();
    assert!(
        tags.contains(&FeatureTag::Permute) && tags.contains(&FeatureTag::Repetition)
    );
    assert!(!tags.contains(&FeatureTag::CrossSymbolAggregate));
    assert_eq!(input_limit_from_query(&query), 1_024);
    assert_eq!(generator.generated_input_limit(), 1_024);
}

#[test]
fn metadata_profile_targets_datafusion_only_metadata_measures() {
    for trino in [false, true] {
        let mut generator = QueryGenerator::new(0)
            .with_profile(FuzzProfile::MetadataHeavy)
            .with_trino_compatibility(trino);
        let query = generator.generate_query();
        let tags = generator.query_metadata.as_ref().unwrap().feature_tags();
        assert!(query.contains("ALL ROWS PER MATCH") && query.contains("{-"));
        assert!(query.contains("CLASSIFIER() AS m_class"));
        for (function, alias, tag) in [
            (
                "MATCH_SEQUENCE_NUMBER()",
                "m_seq",
                QueryFeatureTag::MatchSequenceNumberMeasure,
            ),
            ("EXCLUDED()", "m_excluded", QueryFeatureTag::ExcludedMeasure),
        ] {
            assert_eq!(query.contains(function), !trino);
            assert_eq!(selected_columns(&query).contains(&alias), !trino);
            assert_eq!(tags.contains(&tag), !trino);
        }
        assert!(tags.contains(&QueryFeatureTag::Exclusion));
    }
}

#[test]
fn generated_patterns_do_not_append_elements_after_end_anchor() {
    for (profile, seed) in [
        (FuzzProfile::Balanced, 1),
        (FuzzProfile::OptimizerHeavy, 1),
        (FuzzProfile::ExclusionHeavy, 16),
    ] {
        let query = QueryGenerator::new(seed)
            .with_profile(profile)
            .generate_query();
        let pattern = pattern_clause(&query);
        let end = pattern.find('$').expect("terminal-anchor witness");
        assert_eq!(pattern[end..].trim(), "$");
    }
}

#[test]
fn trino_compatible_mode_omits_datafusion_only_metadata_measure() {
    let query = QueryGenerator::new(0)
        .with_trino_compatibility(true)
        .generate_query();
    assert!(
        query.contains("ALL ROWS PER MATCH") && query.contains("CLASSIFIER() AS m_class")
    );
    for (function, alias) in [
        ("MATCH_SEQUENCE_NUMBER()", "m_seq"),
        ("EXCLUDED()", "m_excluded"),
    ] {
        assert!(!query.contains(function));
        assert!(!selected_columns(&query).contains(&alias));
    }
}

#[test]
fn precedence_cases_cover_nested_nullable_patterns() {
    let mut masks = BTreeSet::new();
    let (mut nested, mut nullable, mut normal_nested, mut trino_nullable) =
        (false, false, false, false);
    for seed in 0..8 {
        let mut generator = QueryGenerator::new_with_mode(seed, true);
        let query = generator.generate_query();
        let case = generator.precedence_case().unwrap();
        assert!((1..=2).contains(&case.partitions.len()));
        for (partition, rows) in case.partitions.iter().enumerate() {
            assert!((2..=8).contains(&rows.len()));
            for (row, [a, b, c]) in rows.iter().enumerate() {
                assert!(query.contains(&format!(
                    "({}, {}, {a}, {b}, {c})",
                    partition + 1,
                    row + 1
                )));
            }
        }
        assert_eq!(
            generator.generated_input_limit() as usize,
            case.partitions.iter().map(Vec::len).sum::<usize>()
        );
        assert!(query.contains(&format!("PATTERN ({})", case.pattern)));
        assert!(
            query.starts_with("WITH input(k, seq, a, b, c) AS")
                && !query.contains("LIMIT")
        );
        assert!(!define_section(&query).contains("COUNT("));
        masks.extend(case.partitions.iter().flatten().copied());
        let tags = generator.query_metadata.as_ref().unwrap().feature_tags();
        nested |= tags.contains(&QueryFeatureTag::PatternNestedQuantifier);
        nullable |= tags.contains(&QueryFeatureTag::PatternNullableAlternative);
        let mut normal =
            QueryGenerator::new(seed).with_profile(FuzzProfile::OptimizerHeavy);
        normal.generate_query();
        normal_nested |= normal
            .query_metadata
            .as_ref()
            .unwrap()
            .feature_tags()
            .contains(&QueryFeatureTag::PatternNestedQuantifier);
        let mut trino =
            QueryGenerator::new_with_mode(seed, true).with_trino_compatibility(true);
        trino.generate_query();
        assert!(
            !trino
                .precedence_case()
                .unwrap()
                .pattern
                .structural_info()
                .can_match_empty()
        );
        trino_nullable |= trino
            .query_metadata
            .as_ref()
            .unwrap()
            .feature_tags()
            .contains(&QueryFeatureTag::PatternNullableAlternative);
    }
    assert!(
        nested && nullable && normal_nested && trino_nullable,
        "directed seed witnesses must be nonvacuous"
    );
    assert_eq!(masks.len(), 8);
}

fn selected_columns(query: &str) -> Vec<&str> {
    let select_start = query
        .rfind("\nSELECT ")
        .map(|idx| idx + 1)
        .unwrap_or_else(|| {
            assert!(query.starts_with("SELECT "));
            0
        });
    let after_select = query[select_start..].strip_prefix("SELECT ").unwrap();
    let select_end = after_select.find("\nFROM ").unwrap();
    after_select[..select_end]
        .split(", ")
        .map(str::trim)
        .collect()
}

fn output_order_by_clause(query: &str) -> &str {
    let order_start = query.rfind("\nORDER BY ").unwrap();
    let clause = &query[order_start + "\nORDER BY ".len()..];
    clause.split("\nLIMIT").next().unwrap()
}

fn input_limit_from_query(query: &str) -> u32 {
    let re = Regex::new(r"ORDER BY [^\n]+(?:\n  )?LIMIT ([0-9]+)").unwrap();
    let captures = re
        .captures(query)
        .unwrap_or_else(|| panic!("missing input LIMIT in query:\n{query}"));
    captures[1].parse().unwrap()
}

fn pattern_clause(query: &str) -> &str {
    let start = query.find("PATTERN (").unwrap() + "PATTERN (".len();
    let rest = &query[start..];
    let end = rest.find("\n  DEFINE").unwrap();
    rest[..end].strip_suffix(')').unwrap_or(&rest[..end])
}

fn pattern_has_repetition(pattern: &str) -> bool {
    pattern.contains('*')
        || pattern.contains('+')
        || pattern.contains('?')
        || pattern
            .as_bytes()
            .windows(2)
            .any(|window| window[0] == b'{' && window[1].is_ascii_digit())
}

fn pattern_can_match_empty(pattern: &str) -> bool {
    let tokens = pattern
        .split_whitespace()
        .filter(|token| *token != "^" && *token != "$")
        .collect::<Vec<_>>();
    tokens == ["A*", "B?"]
}

fn define_section(query: &str) -> &str {
    let start = query.find("DEFINE").unwrap();
    &query[start..]
}

fn measures_section(query: &str) -> &str {
    let start = query.find("MEASURES").unwrap();
    let rest = &query[start..];
    let end = rest
        .find("\n  ONE ROW PER MATCH")
        .or_else(|| rest.find("\n  ALL ROWS PER MATCH"))
        .unwrap();
    &rest[..end]
}

fn partition_columns(partition_by: &str) -> Vec<&str> {
    if partition_by.is_empty() {
        Vec::new()
    } else {
        partition_by
            .strip_prefix("PARTITION BY ")
            .unwrap()
            .split(", ")
            .collect()
    }
}

fn order_columns(order_by: &str) -> Vec<&str> {
    order_by
        .strip_prefix("ORDER BY ")
        .unwrap()
        .split(", ")
        .map(|clause| clause.split_whitespace().next().unwrap())
        .collect()
}

fn assert_desc_has_explicit_nulls(order_by: &str, context: &str) {
    for clause in order_by.split(", ") {
        if clause.contains(" DESC") {
            assert!(
                clause.contains("NULLS FIRST") || clause.contains("NULLS LAST"),
                "DESC ordering must specify NULLS FIRST/LAST: {clause}\n{context}"
            );
        }
    }
}

fn assert_no_duplicate_permute_symbols(pattern: &str) {
    let mut rest = pattern;
    while let Some(idx) = rest.find("PERMUTE(") {
        let after_start = &rest[idx + "PERMUTE(".len()..];
        let end = after_start.find(')').unwrap();
        let inner = &after_start[..end];
        let symbols = inner.split(',').map(str::trim).collect::<Vec<_>>();
        let unique = symbols.iter().copied().collect::<BTreeSet<_>>();
        assert_eq!(
            symbols.len(),
            unique.len(),
            "PERMUTE should not duplicate symbols in pattern {pattern}"
        );
        rest = &after_start[end + 1..];
    }
}

mod stateful;
