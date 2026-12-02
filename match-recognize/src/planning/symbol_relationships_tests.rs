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

//! Unit tests for symbol predicate relationship analysis.

use crate::compat::Metadata;
use datafusion::arrow::datatypes::{ArrowPrimitiveType, DataType, Field, Float16Type};
use datafusion::common::DFSchema;
use datafusion::logical_expr::{Expr, col, lit};

use super::*;

fn relationships(a: &Expr, b: &Expr, schema: &DFSchemaRef) -> SymbolRelationships {
    analyze_all_symbol_relationships(
        &[
            NamedExpr {
                name: "A".into(),
                expr: a.clone(),
            },
            NamedExpr {
                name: "B".into(),
                expr: b.clone(),
            },
        ],
        schema,
        &Default::default(),
    )
}

fn schema() -> DFSchemaRef {
    Arc::new(
        DFSchema::new_with_metadata(
            [
                ("x", DataType::Int64),
                ("y", DataType::Int64),
                ("price", DataType::Int64),
                ("category", DataType::Utf8),
                ("type", DataType::Utf8),
                ("float16", DataType::Float16),
                ("float32", DataType::Float32),
                ("float", DataType::Float64),
            ]
            .into_iter()
            .map(|(name, ty)| (None, Arc::new(Field::new(name, ty, true))))
            .collect(),
            Metadata::new(),
        )
        .unwrap(),
    )
}

fn is_predicate_subset(a: &Expr, b: &Expr) -> bool {
    relationships(a, b, &schema())
        .implies
        .contains(&("A".into(), "B".into()))
}

fn are_expressions_disjoint(a: &Expr, b: &Expr) -> bool {
    !relationships(a, b, &schema()).disjoint.is_empty()
}

#[test]
fn different_expressions_can_have_equal_values() {
    let a = col("x").eq(col("y") + lit(1));
    let b = col("x").eq(col("price") + col("y"));
    let result = relationships(&a, &b, &schema());
    assert!(result.disjoint.is_empty());
    assert!(result.implies.is_empty());
}

#[test]
fn qualified_columns_are_distinct_inputs() {
    let a = col("a.x").eq(lit(1));
    let b = col("b.x").eq(lit(2));
    let schema = Arc::new(
        DFSchema::new_with_metadata(
            ["a", "b"]
                .into_iter()
                .map(|name| {
                    (
                        Some(name.into()),
                        Arc::new(Field::new("x", DataType::Int64, true)),
                    )
                })
                .collect(),
            Metadata::new(),
        )
        .unwrap(),
    );
    let result = relationships(&a, &b, &schema);
    assert!(result.disjoint.is_empty());
    assert!(result.implies.is_empty());
    assert!(
        relationships(&a, &col("b.x").eq(lit(1)), &schema)
            .implies
            .is_empty()
    );
}

#[test]
fn test_get_disjoint_symbol_pairs_relations() {
    // lineitem.x < total.total_rows vs lineitem.x >= total.total_rows
    let defines = vec![
        NamedExpr {
            name: "A".to_string(),
            expr: Expr::Column(datafusion::common::Column::new(Some("lineitem"), "x"))
                .lt(Expr::Column(datafusion::common::Column::new(
                    Some("total"),
                    "total_rows",
                ))),
        },
        NamedExpr {
            name: "B".to_string(),
            expr: Expr::Column(datafusion::common::Column::new(
                Some("total"),
                "total_rows",
            ))
            .lt_eq(Expr::Column(datafusion::common::Column::new(
                Some("lineitem"),
                "x",
            ))),
        },
    ];
    let schema = Arc::new(
        DFSchema::new_with_metadata(
            vec![
                (
                    Some("lineitem".into()),
                    Arc::new(Field::new("x", DataType::Int64, true)),
                ),
                (
                    Some("total".into()),
                    Arc::new(Field::new("total_rows", DataType::Int64, true)),
                ),
            ],
            Metadata::new(),
        )
        .unwrap(),
    );
    let pairs =
        analyze_all_symbol_relationships(&defines, &schema, &Default::default()).disjoint;
    assert_eq!(pairs.len(), 1);
    assert!(pairs.contains(&("A".to_string(), "B".to_string())));
}

#[test]
fn literal_proofs_follow_input_coercion() {
    let a = col("float").eq(lit(9_007_199_254_740_992_i64));
    let b = col("float").eq(lit(9_007_199_254_740_993_i64));
    assert!(!are_expressions_disjoint(&a, &b));
    assert!(is_predicate_subset(&a, &b));
    assert!(is_predicate_subset(&b, &a));

    let bound = col("x").lt_eq(lit(3_i32));
    assert!(!are_expressions_disjoint(&bound, &col("x").eq(lit(3_i64))));
    assert!(are_expressions_disjoint(&bound, &col("x").eq(lit(4_i64))));
}

#[test]
fn unsupported_and_context_dependent_proofs_are_unknown() {
    let random = datafusion::functions::math::random()
        .call(vec![])
        .lt(lit(0.5));
    let now = datafusion::functions::datetime::now(&Default::default())
        .call(vec![])
        .is_not_null();
    for predicate in [col("missing"), col("missing").eq(lit(1)), random, now] {
        let result = relationships(&predicate, &predicate, &schema());
        assert!(result.disjoint.is_empty());
        assert!(result.implies.is_empty(), "{predicate}");
    }
}

#[test]
fn predicate_relationships_distinguish_direction_overlap_and_disjointness() {
    for (left, right, implications, disjoint) in [
        (
            col("x").eq(lit(5)),
            col("x").lt(lit(10)),
            vec![("A", "B")],
            false,
        ),
        (
            col("price").lt(lit(10)),
            col("price").lt(lit(50)),
            vec![("A", "B")],
            false,
        ),
        (
            col("price").lt(lit(10)),
            col("price").gt(lit(5)),
            vec![],
            false,
        ),
        (
            col("price").lt(lit(10)),
            col("price").gt_eq(lit(50)),
            vec![],
            true,
        ),
    ] {
        let result = relationships(&left, &right, &schema());
        assert_eq!(
            result.implies,
            implications
                .into_iter()
                .map(|(a, b)| (a.into(), b.into()))
                .collect::<Vec<_>>(),
            "{left} / {right}"
        );
        assert_eq!(
            result.disjoint,
            if disjoint {
                vec![("A".into(), "B".into())]
            } else {
                vec![]
            }
        );
    }
}

#[test]
fn range_equality_disjointness_observes_strict_and_inclusive_boundaries() {
    for (range, value, expected) in [
        (col("x").lt(lit(3)), 3, true),
        (col("x").gt(lit(3)), 3, true),
        (col("x").lt_eq(lit(3)), 3, false),
        (col("x").gt_eq(lit(3)), 3, false),
        (col("x").lt(lit(3)), 5, true),
        (col("x").lt_eq(lit(3)), 5, true),
        (col("x").gt(lit(5)), 3, true),
        (col("x").gt_eq(lit(5)), 3, true),
        (col("x").lt(lit(5)), 3, false),
        (col("x").gt(lit(3)), 5, false),
    ] {
        let equality = col("x").eq(lit(value));
        for (left, right) in [(&range, &equality), (&equality, &range)] {
            let result = relationships(left, right, &schema());
            assert_eq!(
                result.disjoint,
                if expected {
                    vec![("A".into(), "B".into())]
                } else {
                    vec![]
                },
                "{left} / {right}"
            );
        }
    }
}

#[test]
fn test_string_equality_disjointness() {
    // category = "cat1" and category = "cat2" are disjoint
    let cat1 = col("category").eq(lit("cat1"));
    let cat2 = col("category").eq(lit("cat2"));
    assert!(are_expressions_disjoint(&cat1, &cat2));
    assert!(are_expressions_disjoint(&cat2, &cat1));

    // category = "cat1" and category = "cat1" are NOT disjoint (identical)
    let cat1_dup = col("category").eq(lit("cat1"));
    assert!(!are_expressions_disjoint(&cat1, &cat1_dup));

    // Different columns with same value are NOT disjoint
    let type_cat1 = col("type").eq(lit("cat1"));
    assert!(!are_expressions_disjoint(&cat1, &type_cat1));
}

#[test]
fn equivalent_predicates_publish_both_implications() {
    let left = col("x").lt(lit(10));
    for right in [left.clone(), Expr::Not(Box::new(col("x").gt_eq(lit(10))))] {
        let result = relationships(&left, &right, &schema());
        assert_eq!(
            result.implies,
            [("A".into(), "B".into()), ("B".into(), "A".into())]
        );
        assert!(result.disjoint.is_empty());
    }
}

#[test]
fn test_compound_implication() {
    let strict = col("x").lt(lit(5)).and(col("y").lt(lit(5)));
    let loose = col("x").lt(lit(10)).and(col("y").lt(lit(10)));

    assert!(is_predicate_subset(&strict, &loose));
    assert!(!is_predicate_subset(&loose, &strict));
}

#[test]
fn test_or_implication() {
    let eq5 = col("x").eq(lit(5));
    let eq5_or_10 = col("x").eq(lit(5)).or(col("x").eq(lit(10)));

    assert!(is_predicate_subset(&eq5, &eq5_or_10));
    assert!(!is_predicate_subset(&eq5_or_10, &eq5));
}

#[test]
fn integer_in_list_implication_uses_coerced_sql_equality() {
    for (equality, membership, expected) in [
        (
            col("x").eq(lit(5_i32)),
            col("x").in_list(vec![lit(10_i64), lit(5_i32)], false),
            true,
        ),
        (
            col("x").eq(lit(7)),
            col("x").in_list(vec![lit(5), lit(10)], false),
            false,
        ),
        (
            col("x").eq(lit(5)),
            col("x").in_list(vec![lit(5), lit(ScalarValue::Int64(None))], false),
            true,
        ),
        (
            col("x").eq(lit(10)),
            col("x").in_list(vec![lit(5), lit(ScalarValue::Int64(None))], false),
            false,
        ),
        (
            col("x").eq(lit(5)),
            col("x").in_list(vec![lit(5), lit(10)], true),
            false,
        ),
        (
            col("x").eq(lit(5)),
            col("y").in_list(vec![lit(5), lit(10)], false),
            false,
        ),
        (
            col("x").eq(lit(5)),
            col("x").in_list(vec![col("y"), lit(10)], false),
            false,
        ),
    ] {
        assert_eq!(
            is_predicate_subset(&equality, &membership),
            expected,
            "{equality} implies {membership}"
        );
    }
}

#[test]
fn retained_floating_in_list_implication_matches_binary_equality() {
    type Float16 = <Float16Type as ArrowPrimitiveType>::Native;

    let input_schema = schema();
    let simplifier = ExprSimplifier::new(
        SimplifyContext::builder()
            .with_schema(Arc::clone(&input_schema))
            .build(),
    );
    let f16_lit = |bits| lit(ScalarValue::Float16(Some(Float16::from_bits(bits))));
    for (column, zero, negative_zero, nan, other_nan) in [
        (
            "float16",
            f16_lit(0),
            f16_lit(0x8000),
            f16_lit(0x7e01),
            f16_lit(0x7e02),
        ),
        (
            "float32",
            lit(0.0_f32),
            lit(-0.0_f32),
            lit(f32::from_bits(0x7fc0_0001)),
            lit(f32::from_bits(0x7fc0_0002)),
        ),
        (
            "float",
            lit(0.0_f64),
            lit(-0.0_f64),
            lit(f64::from_bits(0x7ff8_0000_0000_0001)),
            lit(f64::from_bits(0x7ff8_0000_0000_0002)),
        ),
    ] {
        let data_type = zero.get_type(&input_schema).unwrap();
        let fillers = [1, 2, 3].map(|value| {
            lit(ScalarValue::Int32(Some(value)).cast_to(&data_type).unwrap())
        });
        for (needle, member, expected) in [
            (&negative_zero, &zero, true),
            (&zero, &negative_zero, true),
            (&nan, &nan, true),
            (&nan, &other_nan, false),
        ] {
            let equality = col(column).eq(needle.clone());
            let membership = simplifier
                .simplify(
                    col(column).in_list(
                        std::iter::once(member.clone())
                            .chain(fillers.clone())
                            .collect(),
                        false,
                    ),
                )
                .unwrap();
            assert!(
                matches!(&membership, Expr::InList(list) if list.list.len() == 4),
                "the regression must exercise retained IN: {membership}"
            );
            assert_eq!(
                is_pair_subset(&equality, &membership, &simplifier),
                expected,
                "{column}: {equality} implies {membership}"
            );
        }
    }

    assert!(
        PredicatePairAnalysis::new(
            &col("float").eq(lit(-0.0_f64)),
            &col("float")
                .eq(lit(-0.0_f64))
                .or(col("float").eq(lit(1.0_f64))),
            &simplifier,
        )
        .is_subset()
    );
}

#[test]
fn floating_in_list_implication_uses_coerced_sql_equality() {
    assert!(is_predicate_subset(
        &col("float").eq(lit(-0.0_f64)),
        &col("float").in_list(
            vec![lit(0.0_f64), lit(1.0_f64), lit(2.0_f64), lit(3.0_f64)],
            false,
        ),
    ));
    assert!(is_predicate_subset(
        &col("float").eq(lit(9_007_199_254_740_993_i64)),
        &col("float").in_list(
            vec![lit(9_007_199_254_740_992_i64), lit(10), lit(20), lit(30)],
            false,
        ),
    ));
}

fn schema_with_metadata() -> DFSchemaRef {
    Arc::new(
        DFSchema::new_with_metadata(
            [
                ("x", DataType::Int64),
                ("y", DataType::Int64),
                (MatchMetadataColumn::Classifier.as_ref(), DataType::Utf8),
                (MatchMetadataColumn::Excluded.as_ref(), DataType::Boolean),
                (MatchMetadataColumn::MatchNumber.as_ref(), DataType::Int64),
            ]
            .into_iter()
            .map(|(name, ty)| (None, Arc::new(Field::new(name, ty, true))))
            .chain([(
                None,
                Arc::new(Field::new(
                    classifier_bits_col_name("A"),
                    DataType::Boolean,
                    true,
                )),
            )])
            .collect(),
            Metadata::new(),
        )
        .unwrap(),
    )
}

#[test]
fn symbol_dependent_metadata_does_not_prove_equivalence_implication_or_disjointness() {
    let schema = schema_with_metadata();
    let classifier = col(MatchMetadataColumn::Classifier.as_ref());
    let excluded = col(MatchMetadataColumn::Excluded.as_ref());
    let classifier_a = col(classifier_bits_col_name("A"));

    for (left, right) in [
        (
            classifier.clone().eq(lit("A")),
            classifier.clone().eq(lit("A")),
        ),
        (classifier.clone().eq(lit("A")), classifier.eq(lit("B"))),
        (
            excluded.clone().eq(lit(true)),
            excluded.clone().eq(lit(true)),
        ),
        (excluded.clone().eq(lit(true)), excluded.eq(lit(false))),
        (
            classifier_a.clone().eq(lit(true)),
            classifier_a.clone().eq(lit(true)),
        ),
        (
            classifier_a.clone().eq(lit(true)),
            classifier_a.eq(lit(false)),
        ),
    ] {
        let result = relationships(&left, &right, &schema);
        assert!(result.implies.is_empty(), "{left} / {right}");
        assert!(result.disjoint.is_empty(), "{left} / {right}");
    }
}

#[test]
fn symbol_dependent_metadata_preserves_static_conjunct_proofs() {
    let schema = schema_with_metadata();
    let classifier = col(MatchMetadataColumn::Classifier.as_ref());
    let excluded = col(MatchMetadataColumn::Excluded.as_ref());

    let disjoint = relationships(
        &col("x").lt(lit(10)).and(classifier.clone().eq(lit("A"))),
        &col("x").gt_eq(lit(10)).and(classifier.clone().eq(lit("B"))),
        &schema,
    );
    assert_eq!(disjoint.disjoint, [("A".into(), "B".into())]);
    assert!(disjoint.implies.is_empty());

    let implies = relationships(
        &col("x").lt(lit(5)).and(excluded.eq(lit(true))),
        &col("x").lt(lit(10)),
        &schema,
    );
    assert_eq!(implies.implies, [("A".into(), "B".into())]);
    assert!(implies.disjoint.is_empty());

    let match_num = col(MatchMetadataColumn::MatchNumber.as_ref());
    let static_meta = relationships(
        &match_num.clone().eq(lit(1_i64)),
        &match_num.eq(lit(2_i64)),
        &schema,
    );
    assert_eq!(static_meta.disjoint, [("A".into(), "B".into())]);
}

#[test]
fn fallible_predicates_do_not_prove_disjointness_or_implication() {
    let schema = schema();
    let div_positive = (lit(1_i64) / col("y")).gt(lit(0_i64));

    // A fallible leading conjunct blocks disjointness even when a later conjunct
    // contradicts the other symbol.
    let leading_fallible = relationships(
        &col("x").eq(lit(1_i64)),
        &div_positive.clone().and(col("x").eq(lit(2_i64))),
        &schema,
    );
    assert!(leading_fallible.disjoint.is_empty());
    assert!(leading_fallible.implies.is_empty());

    // A fallible conjunct before FALSE must not simplify to an implication/disjointness.
    let fallible_false = relationships(
        &col("x").eq(lit(1_i64)),
        &div_positive.clone().and(lit(false)),
        &schema,
    );
    assert!(fallible_false.disjoint.is_empty());
    assert!(fallible_false.implies.is_empty());

    // A fallible tail still blocks implication because pruning the subset branch
    // skips it on rows where the leading conjunct is true.
    let trailing_fallible_subset = relationships(
        &col("x").gt(lit(0_i64)),
        &col("x").eq(lit(1_i64)).and(div_positive.clone()),
        &schema,
    );
    assert!(trailing_fallible_subset.implies.is_empty());
    assert!(trailing_fallible_subset.disjoint.is_empty());

    // A safe leading Boolean guard before a fallible tail retains disjointness
    // (without implication) so guarded match-aware predicates can still promote.
    let guarded_disjoint = relationships(
        &col("x").eq(lit(1_i64)),
        &col("x").eq(lit(2_i64)).and(div_positive),
        &schema,
    );
    assert_eq!(guarded_disjoint.disjoint, [("A".into(), "B".into())]);
    assert!(guarded_disjoint.implies.is_empty());
}
