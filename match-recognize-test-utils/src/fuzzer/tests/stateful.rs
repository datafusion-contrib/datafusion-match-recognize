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

//! Grammar coverage for match-aware DEFINEs.

use super::*;

#[test]
fn normal_mode_exercises_metadata_measures_and_aggregate_defines() {
    for (seed, measures, defines) in [
        (
            0,
            vec![
                "CLASSIFIER() AS m_class",
                "MATCH_SEQUENCE_NUMBER() AS m_seq",
                "AVG(CAST(",
            ],
            vec!["AVG(CAST("],
        ),
        (
            1,
            vec!["EXCLUDED() AS m_excluded"],
            vec!["PREV(", "FIRST(", "SUM(C."],
        ),
        (
            3,
            vec!["SUM(E.l_partkey)", "NEXT(A.l_partkey, 1, 0)"],
            vec!["SUM("],
        ),
    ] {
        let query = QueryGenerator::new(seed).generate_query();
        for expected in measures {
            assert!(
                measures_section(&query).contains(expected),
                "{expected}: {query}"
            );
        }
        for expected in defines {
            assert!(
                define_section(&query).contains(expected),
                "{expected}: {query}"
            );
        }
        assert_unqualified_define_navigation(define_section(&query), &query);
    }
}

#[test]
fn cross_symbol_aggregate_defines_use_tractability_cap() {
    for (seed, limit, repeated) in [(0, 64, true), (8, 1_024, false), (4_012, 64, true)] {
        let mut generator = QueryGenerator::new(seed)
            .with_profile(FuzzProfile::DeferredHeavy)
            .with_trino_compatibility(true);
        let query = generator.generate_query();
        let tags = generator.pattern_metadata.as_ref().unwrap().feature_tags();
        assert!(tags.contains(&FeatureTag::CrossSymbolAggregate));
        assert_eq!(tags.contains(&FeatureTag::Repetition), repeated);
        assert!(define_has_cross_symbol_reference(define_section(&query)));
        assert_eq!(generator.generated_input_limit(), limit);
        assert_eq!(input_limit_from_query(&query), limit);
        if seed == 4_012 {
            assert!(
                query.contains("ONE ROW PER MATCH")
                    && query.contains("AFTER MATCH SKIP TO NEXT ROW")
            );
            assert!(!query.contains("\n  PARTITION BY "));
            assert!(query.contains("PERMUTE("));
        }
    }
}

#[test]
fn repeated_deferred_history_timeout_shapes_use_tight_cap() {
    let mut generator = QueryGenerator::new(1_781_435_126)
        .with_profile(FuzzProfile::DeferredHeavy)
        .with_trino_compatibility(true);
    let query = generator.generate_query();
    let tags = generator.pattern_metadata.as_ref().unwrap().feature_tags();
    assert!(
        tags.contains(&FeatureTag::CrossSymbolAggregate)
            && tags.contains(&FeatureTag::Repetition)
    );
    assert_eq!(generator.generated_input_limit(), 64);
    assert_eq!(input_limit_from_query(&query), 64);
}

#[test]
fn path_history_profile_targets_reconstruction_surface() {
    for (seed, rows, skip) in [
        (0, "ALL ROWS PER MATCH", "AFTER MATCH SKIP TO LAST C"),
        (1, "ONE ROW PER MATCH", "AFTER MATCH SKIP TO FIRST B"),
    ] {
        let mut generator =
            QueryGenerator::new(seed).with_profile(FuzzProfile::PathHistoryHeavy);
        let query = generator.generate_query();
        let tags = generator.query_metadata.as_ref().unwrap().feature_tags();
        for expected in [
            QueryFeatureTag::PathHistoryReconstruction,
            QueryFeatureTag::CrossSymbolAggregateDefine,
            QueryFeatureTag::StatefulAggregateDefine,
        ] {
            assert!(tags.contains(&expected));
        }
        assert!(query.contains(rows) && query.contains(skip));
        assert!(define_section(&query).contains("SUM(A.l_suppkey)"));
        let pattern = pattern_clause(&query);
        assert!(
            pattern_has_repetition(pattern)
                && (pattern.contains('|') || pattern.contains("PERMUTE("))
        );
        assert_eq!(input_limit_from_query(&query), 64);
    }
}

#[test]
fn deferred_heavy_profile_emits_nonconstant_aggregate_defines() {
    for trino in [false, true] {
        let query = QueryGenerator::new(0)
            .with_profile(FuzzProfile::DeferredHeavy)
            .with_trino_compatibility(trino)
            .generate_query();
        let define = define_section(&query);
        assert!(define.contains("SUM(B.l_suppkey)"));
        assert_eq!(define.contains(" FILTER (WHERE "), !trino);
        assert!(!define.contains("COUNT(DISTINCT"));
    }
    let query = QueryGenerator::new(1)
        .with_profile(FuzzProfile::DeferredHeavy)
        .with_trino_compatibility(true)
        .generate_query();
    let define = define_section(&query);
    for predicate in ["COUNT(C.*) = 0", "COUNT(D.*) >= 2", "COUNT(C.*) > 1"] {
        assert!(define.contains(predicate));
    }
}

#[test]
fn type_surface_profile_targets_decimal_date_and_text_paths() {
    let mut generator = QueryGenerator::new(0)
        .with_profile(FuzzProfile::TypeSurfaceHeavy)
        .with_trino_compatibility(true);
    let query = generator.generate_query();
    let measures = measures_section(&query);
    for expected in [
        "FIRST(B.l_extendedprice) AS m_decimal_first",
        "NEXT(C.l_extendedprice, 1) AS m_decimal_next",
        "LAST(D.l_receiptdate) AS m_date_last",
        "PREV(E.l_receiptdate, 1) AS m_date_prev",
        "FIRST(B.l_returnflag) AS m_text_first",
        "NEXT(C.l_returnflag, 1) AS m_text_next",
    ] {
        assert!(measures.contains(expected));
    }
    let tags = generator.query_metadata.as_ref().unwrap().feature_tags();
    for expected in [
        QueryFeatureTag::DecimalTypeSurface,
        QueryFeatureTag::DateTypeSurface,
        QueryFeatureTag::TextTypeSurface,
    ] {
        assert!(tags.contains(&expected));
    }
    assert!(!query.contains("{-") && !query.contains("EMPTY MATCHES"));
    assert!(define_section(&query).contains("NEXT(l_receiptdate)"));
    let query = QueryGenerator::new_for_dataset(0, false, TpcDataset::Tpcds)
        .with_profile(FuzzProfile::TypeSurfaceHeavy)
        .with_trino_compatibility(true)
        .generate_query();
    let measures = measures_section(&query);
    assert!(measures.contains("FIRST(B.sr_return_amt) AS m_decimal_first"));
    assert!(measures.contains("NEXT(C.sr_return_amt, 1) AS m_decimal_next"));
}

#[test]
fn trino_compatible_deferred_heavy_tautologies_use_typed_zero_products() {
    for (seed, function, zero) in [
        (0, "SUM(CAST(", "CAST(0 AS BIGINT)"),
        (4, "AVG(CAST(", "CAST(0 AS DOUBLE)"),
    ] {
        let query = QueryGenerator::new(seed)
            .with_profile(FuzzProfile::DeferredHeavy)
            .with_trino_compatibility(true)
            .generate_query();
        let define = define_section(&query);
        assert!(define.contains(function) && define.contains(zero));
        assert!(!query.contains(" * 0"));
    }
    let query = QueryGenerator::new_for_dataset(0, false, TpcDataset::Tpcds)
        .with_profile(FuzzProfile::DeferredHeavy)
        .with_trino_compatibility(true)
        .generate_query();
    assert!(!query.contains(" * 0"));
    assert!(define_section(&query).contains("CAST(0 AS BIGINT)"));
}

fn define_has_cross_symbol_reference(define: &str) -> bool {
    for line in define.lines() {
        let line = line.trim();
        let Some((symbol, predicate)) = line.split_once(" AS ") else {
            continue;
        };
        let Some(current_symbol) = symbol.chars().next() else {
            continue;
        };

        for candidate in ['A', 'B', 'C', 'D', 'E'] {
            if candidate != current_symbol && predicate.contains(&format!("{candidate}."))
            {
                return true;
            }
        }
    }

    false
}

fn assert_unqualified_define_navigation(define: &str, query: &str) {
    for function in ["PREV(", "NEXT("] {
        let mut search_start = 0;
        while let Some(idx) = define[search_start..].find(function) {
            let args_start = search_start + idx + function.len();
            let remaining = &define[args_start..];
            let args_end = remaining.find(')').unwrap();
            let args = &remaining[..args_end];
            assert!(
                !args.contains('.'),
                "{function} in DEFINE should use unqualified columns: {args}\n{query}"
            );
            search_start = args_start + args_end + 1;
        }
    }
}
