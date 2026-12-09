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

//! Wire codecs for packed static classification and
//! [`ClassifiedPartitionFilter`].

use std::sync::Arc;

use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::{Result, plan_datafusion_err, plan_err};
use datafusion::physical_plan::proto::{ExecutionPlanDecodeCtx, ExecutionPlanEncodeCtx};
use datafusion_hash_grouped_order::PartitionMaskExtractor;
use datafusion_hash_grouped_order::proto::{
    EncodedPartitionMaskExtractor, ExtensionPartitionMaskExtractorFromProto,
    extension_partition_mask_extractor,
};
use serde::{Deserialize, Serialize};

use crate::core::SymbolId;
use crate::execution::classification::{
    ClassifiedPartitionFilter, ClassifiedPredicate, ColumnPredicate, DemandedPredicate,
    MatchAwareClassification, Neighbor, OffsetExpression, PredicateValidity, StaticAtom,
    StaticClassification, StaticFormula, StaticRule,
};
use crate::proto::{DecodeTables, EncodeTables, ExprRef, serde_proto};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireOffsetExpression {
    predicate: ExprRef,
    inputs: Vec<Neighbor>,
    #[serde(with = "serde_proto")]
    schema: SchemaRef,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WireStaticRule {
    Atom(StaticAtom),
    ColumnFormula(usize, ColumnPredicate),
    Formula(StaticFormula),
    Expr(WireOffsetExpression),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireStaticClassification {
    rules: Vec<(u64, WireStaticRule)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDemandedPredicate {
    classifier: WireStaticClassification,
    symbol_index: usize,
    output: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WireMatchAwareClassification {
    demanded: Vec<WireDemandedPredicate>,
    offsets_only_demanded: bool,
    classifier: WireStaticClassification,
    predicates: Vec<ClassifiedPredicate>,
    eager: u64,
    lane_column: Option<usize>,
    required: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireClassifiedPartitionFilter {
    classifier: WireStaticClassification,
    required: u64,
    alternatives: u64,
}

fn encode_static_rule(
    rule: &StaticRule,
    tables: &mut EncodeTables<'_>,
) -> Result<WireStaticRule> {
    Ok(match rule {
        StaticRule::Constant(v) => WireStaticRule::Atom(StaticAtom::Constant(*v)),
        StaticRule::Literal(c, op, lit) => {
            WireStaticRule::Atom(StaticAtom::Literal(*c, *op, lit.clone()))
        }
        StaticRule::NeighborLiteral(n, op, lit) => {
            WireStaticRule::Atom(StaticAtom::NeighborLiteral(n.clone(), *op, lit.clone()))
        }
        StaticRule::Compare(c, op, n) => {
            WireStaticRule::Atom(StaticAtom::Compare(*c, *op, n.clone()))
        }
        StaticRule::IsNull(n, neg) => {
            WireStaticRule::Atom(StaticAtom::IsNull(n.clone(), *neg))
        }
        StaticRule::ColumnFormula(col, pred) => {
            WireStaticRule::ColumnFormula(*col, pred.clone())
        }
        StaticRule::Formula(f) => WireStaticRule::Formula(f.clone()),
        StaticRule::Expr(e) => WireStaticRule::Expr(WireOffsetExpression {
            predicate: tables.push_expr(e.predicate())?,
            inputs: e.inputs().to_vec(),
            schema: Arc::clone(e.schema()),
        }),
    })
}

fn check_column(col: usize, width: usize, field: &str) -> Result<()> {
    if col >= width {
        return plan_err!(
            "MATCH_RECOGNIZE proto {field} column index {col} out of bounds for schema width {width}"
        );
    }
    Ok(())
}

fn validate_static_rule(rule: &StaticRule, width: usize) -> Result<()> {
    match rule {
        StaticRule::Constant(_) => Ok(()),
        StaticRule::Literal(c, ..) | StaticRule::ColumnFormula(c, _) => {
            check_column(*c, width, "StaticRule")
        }
        StaticRule::NeighborLiteral(n, ..) | StaticRule::IsNull(n, _) => {
            check_column(n.column, width, "StaticRule.neighbor")
        }
        StaticRule::Compare(c, _, n) => {
            check_column(*c, width, "StaticRule::Compare.left")?;
            check_column(n.column, width, "StaticRule::Compare.right")
        }
        StaticRule::Formula(formula) => {
            let mut stack = vec![formula];
            while let Some(node) = stack.pop() {
                match node {
                    StaticFormula::Atom(StaticAtom::Constant(_)) => {}
                    StaticFormula::Atom(StaticAtom::Literal(c, ..)) => {
                        check_column(*c, width, "StaticFormula")?;
                    }
                    StaticFormula::Atom(
                        StaticAtom::NeighborLiteral(n, ..) | StaticAtom::IsNull(n, _),
                    ) => check_column(n.column, width, "StaticFormula.neighbor")?,
                    StaticFormula::Atom(StaticAtom::Compare(c, _, n)) => {
                        check_column(*c, width, "StaticFormula::Compare.left")?;
                        check_column(n.column, width, "StaticFormula::Compare.right")?;
                    }
                    StaticFormula::And(l, r) | StaticFormula::Or(l, r) => {
                        stack.extend([r.as_ref(), l.as_ref()]);
                    }
                }
            }
            Ok(())
        }
        StaticRule::Expr(expr) => {
            if expr.schema().fields().len() != expr.inputs().len() {
                return plan_err!(
                    "MATCH_RECOGNIZE proto OffsetExpression schema width {} does not match {} inputs",
                    expr.schema().fields().len(),
                    expr.inputs().len()
                );
            }
            for input in expr.inputs() {
                check_column(input.column, width, "OffsetExpression.inputs")?;
            }
            Ok(())
        }
    }
}

fn decode_static_rule(
    wire: WireStaticRule,
    input_width: usize,
    tables: &DecodeTables<'_>,
) -> Result<StaticRule> {
    let rule = match wire {
        WireStaticRule::Atom(atom) => match atom {
            StaticAtom::Constant(v) => StaticRule::Constant(v),
            StaticAtom::Literal(c, op, lit) => StaticRule::Literal(c, op, lit),
            StaticAtom::NeighborLiteral(n, op, lit) => {
                StaticRule::NeighborLiteral(n, op, lit)
            }
            StaticAtom::Compare(c, op, n) => StaticRule::Compare(c, op, n),
            StaticAtom::IsNull(n, neg) => StaticRule::IsNull(n, neg),
        },
        WireStaticRule::ColumnFormula(col, pred) => StaticRule::ColumnFormula(col, pred),
        WireStaticRule::Formula(f) => StaticRule::Formula(f),
        WireStaticRule::Expr(e) => {
            let predicate = tables.expr(
                e.predicate,
                e.schema.as_ref(),
                "OffsetExpression.predicate",
            )?;
            StaticRule::Expr(
                OffsetExpression::try_new(predicate, e.inputs, e.schema).ok_or_else(
                    || {
                        plan_datafusion_err!(
                            "Failed to reconstruct decoded OffsetExpression"
                        )
                    },
                )?,
            )
        }
    };
    validate_static_rule(&rule, input_width)?;
    Ok(rule)
}

fn encode_static_classification(
    classifier: &StaticClassification,
    keep_bits: Option<u64>,
    tables: &mut EncodeTables<'_>,
) -> Result<WireStaticClassification> {
    let rules = classifier
        .source_rules()
        .iter()
        .filter(|(bit, _)| keep_bits.is_none_or(|mask| (*bit & mask) != 0))
        .map(|(bit, rule)| Ok((*bit, encode_static_rule(rule, tables)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(WireStaticClassification { rules })
}

fn decode_static_classification(
    wire: WireStaticClassification,
    input_width: usize,
    tables: &DecodeTables<'_>,
) -> Result<Arc<StaticClassification>> {
    let indexed = wire
        .rules
        .into_iter()
        .map(|(bit, wire_rule)| {
            Ok((bit, decode_static_rule(wire_rule, input_width, tables)?))
        })
        .collect::<Result<Vec<_>>>()?;
    StaticClassification::from_indexed_rules(indexed)
        .map(Arc::new)
        .ok_or_else(|| {
            plan_datafusion_err!(
                "Failed to reconstruct StaticClassification from decoded rules"
            )
        })
}

pub(super) fn encode_match_aware_classification(
    classification: &MatchAwareClassification,
    tables: &mut EncodeTables<'_>,
) -> Result<WireMatchAwareClassification> {
    let MatchAwareClassification {
        demanded,
        offsets_only_demanded,
        classifier,
        predicates,
        eager,
        lane_column,
        required,
    } = classification;
    let demanded = demanded
        .iter()
        .map(|d| {
            Ok(WireDemandedPredicate {
                classifier: encode_static_classification(
                    d.classifier.as_ref(),
                    None,
                    tables,
                )?,
                symbol_index: d.symbol.index(),
                output: d.output,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(WireMatchAwareClassification {
        demanded,
        offsets_only_demanded: *offsets_only_demanded,
        classifier: encode_static_classification(classifier.as_ref(), None, tables)?,
        predicates: predicates.clone(),
        eager: *eager,
        lane_column: *lane_column,
        required: *required,
    })
}

fn decode_demanded_symbol_id(
    symbol_index: usize,
    num_symbols: usize,
    has_lane: bool,
) -> Result<SymbolId> {
    let limit = if has_lane {
        num_symbols.min(u64::BITS as usize)
    } else {
        num_symbols
    };
    SymbolId::try_new(symbol_index, limit).ok_or_else(|| {
        plan_datafusion_err!(
            "DemandedPredicate symbol index {symbol_index} out of bounds for {limit} {}symbols",
            if has_lane { "lane " } else { "" }
        )
    })
}

fn validate_classified_predicates(
    predicates: &[ClassifiedPredicate],
    lane_column: Option<usize>,
    raw_width: usize,
    working_width: usize,
) -> Result<()> {
    for p in predicates {
        if let PredicateValidity::Column(col) = p.validity {
            check_column(col, raw_width, "ClassifiedPredicate.validity")?;
        }
        if !p.passthrough {
            check_column(p.output, working_width, "ClassifiedPredicate.output")?;
        }
    }
    if let Some(col) = lane_column {
        check_column(col, working_width, "MatchAwareClassification.lane_column")?;
    }
    Ok(())
}

pub(super) fn decode_match_aware_classification(
    wire: WireMatchAwareClassification,
    num_symbols: usize,
    raw_width: usize,
    working_width: usize,
    tables: &DecodeTables<'_>,
) -> Result<MatchAwareClassification> {
    let has_lane = wire.lane_column.is_some();
    let demanded = wire
        .demanded
        .into_iter()
        .map(|d| {
            let symbol =
                decode_demanded_symbol_id(d.symbol_index, num_symbols, has_lane)?;
            check_column(d.output, working_width, "DemandedPredicate.output")?;
            Ok(DemandedPredicate {
                classifier: decode_static_classification(
                    d.classifier,
                    raw_width,
                    tables,
                )?,
                symbol,
                output: d.output,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let classifier = decode_static_classification(wire.classifier, raw_width, tables)?;
    validate_classified_predicates(
        &wire.predicates,
        wire.lane_column,
        raw_width,
        working_width,
    )?;
    Ok(MatchAwareClassification {
        demanded,
        offsets_only_demanded: wire.offsets_only_demanded,
        classifier,
        predicates: wire.predicates,
        eager: wire.eager,
        lane_column: wire.lane_column,
        required: wire.required,
    })
}

pub(crate) fn encode_classified_partition_filter<const ANY: bool>(
    filter: &ClassifiedPartitionFilter<ANY>,
    ctx: &ExecutionPlanEncodeCtx<'_>,
) -> Result<EncodedPartitionMaskExtractor> {
    let mut tables = EncodeTables::new(ctx);
    // Omit non-required rules: `ClassifiedPartitionFilter::referenced_columns()`
    // intentionally excludes them, so payload narrowing may drop their columns.
    // `filter.alternatives()` is always a subset of `filter.required()`.
    let wire = WireClassifiedPartitionFilter {
        classifier: encode_static_classification(
            filter.classifier(),
            Some(filter.required()),
            &mut tables,
        )?,
        required: filter.required(),
        alternatives: filter.alternatives(),
    };
    let payload = tables.finish(&wire)?;
    Ok(if ANY {
        extension_partition_mask_extractor::<ClassifiedPartitionFilter<true>>(payload)
    } else {
        extension_partition_mask_extractor::<ClassifiedPartitionFilter<false>>(payload)
    })
}

fn validate_partition_filter<const ANY: bool>(
    classifier: &StaticClassification,
    required: u64,
    alternatives: u64,
) -> Result<()> {
    if classifier
        .navigation
        .as_ref()
        .is_some_and(|nav| nav.previous != 0 || nav.following != 0)
    {
        return plan_err!(
            "MATCH_RECOGNIZE proto ClassifiedPartitionFilter classifier cannot require neighbors"
        );
    }
    let filterable = classifier
        .source_rules()
        .iter()
        .filter(|(_, rule)| {
            matches!(
                rule,
                StaticRule::Literal(..)
                    | StaticRule::ColumnFormula(..)
                    | StaticRule::Formula(..)
            )
        })
        .fold(0_u64, |bits, (bit, _)| bits | *bit);
    if required == 0 || (required & !filterable) != 0 {
        return plan_err!(
            "MATCH_RECOGNIZE proto ClassifiedPartitionFilter required mask 0x{required:x} is invalid for filterable bits 0x{filterable:x}"
        );
    }
    let valid_alternatives = if ANY {
        alternatives != 0 && (alternatives & !required) == 0
    } else {
        alternatives == 0
    };
    if !valid_alternatives {
        return plan_err!(
            "MATCH_RECOGNIZE proto ClassifiedPartitionFilter alternatives mask 0x{alternatives:x} is invalid for ANY={ANY}, required=0x{required:x}"
        );
    }
    Ok(())
}

fn decode_classified_partition_filter<const ANY: bool>(
    payload: &[u8],
    input_schema: &Schema,
    ctx: &ExecutionPlanDecodeCtx<'_>,
) -> Result<Arc<dyn PartitionMaskExtractor>> {
    let (wire, tables) = DecodeTables::decode_bytes::<WireClassifiedPartitionFilter>(
        payload,
        ctx,
        "ClassifiedPartitionFilter",
    )?;
    let classifier = decode_static_classification(
        wire.classifier,
        input_schema.fields().len(),
        &tables,
    )?;
    validate_partition_filter::<ANY>(&classifier, wire.required, wire.alternatives)?;
    let filter = ClassifiedPartitionFilter::<ANY>::from_proto_parts(
        classifier,
        wire.required,
        wire.alternatives,
    );
    Ok(Arc::new(filter))
}

impl ExtensionPartitionMaskExtractorFromProto for ClassifiedPartitionFilter<true> {
    const NAME: &'static str = "datafusion-match-recognize.ClassifiedPartitionFilterAny";

    fn try_from_proto(
        payload: &[u8],
        input_schema: &Schema,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn PartitionMaskExtractor>> {
        decode_classified_partition_filter::<true>(payload, input_schema, ctx)
    }
}

impl ExtensionPartitionMaskExtractorFromProto for ClassifiedPartitionFilter<false> {
    const NAME: &'static str = "datafusion-match-recognize.ClassifiedPartitionFilterAll";

    fn try_from_proto(
        payload: &[u8],
        input_schema: &Schema,
        ctx: &ExecutionPlanDecodeCtx<'_>,
    ) -> Result<Arc<dyn PartitionMaskExtractor>> {
        decode_classified_partition_filter::<false>(payload, input_schema, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::Literal;

    #[test]
    fn rejects_invalid_classification_and_filter_bounds() {
        let (lit, eq) = (ScalarValue::Int32(Some(1)), Operator::Eq);
        let nb = |column, shift| Neighbor {
            column,
            shift,
            default: None,
        };
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let expr = OffsetExpression::try_new(
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
            vec![nb(2, -1)],
            schema,
        )
        .unwrap();
        for rule in [
            StaticRule::Literal(2, eq, lit.clone()),
            StaticRule::NeighborLiteral(nb(2, -1), eq, lit.clone()),
            StaticRule::ColumnFormula(2, ColumnPredicate::Compare(eq, lit.clone())),
            StaticRule::Compare(0, eq, nb(2, 0)),
            StaticRule::Compare(2, eq, nb(0, 0)),
            StaticRule::IsNull(nb(2, 0), false),
            StaticRule::Formula(StaticFormula::Atom(StaticAtom::Literal(
                2,
                eq,
                lit.clone(),
            ))),
            StaticRule::Expr(expr),
        ] {
            assert!(validate_static_rule(&rule, 2).is_err());
        }
        assert!(
            validate_static_rule(&StaticRule::Literal(1, eq, lit.clone()), 2).is_ok()
        );
        assert!(decode_demanded_symbol_id(0, 8, true).is_err());
        assert!(decode_demanded_symbol_id(0, 8, false).is_err());
        assert!(decode_demanded_symbol_id(64, 100, true).is_err());
        assert!(decode_demanded_symbol_id(64, 100, false).is_ok());
        assert!(decode_demanded_symbol_id(100, 100, false).is_err());
        assert!(decode_demanded_symbol_id(63, 100, true).is_ok());

        let p = |passthrough, output, validity| ClassifiedPredicate {
            passthrough,
            output,
            validity,
            ..Default::default()
        };
        assert!(
            validate_classified_predicates(
                &[p(false, 0, PredicateValidity::Column(2))],
                None,
                2,
                3
            )
            .is_err()
        );
        assert!(
            validate_classified_predicates(
                &[p(false, 3, PredicateValidity::NonNull)],
                None,
                2,
                3
            )
            .is_err()
        );
        assert!(validate_classified_predicates(&[], Some(3), 2, 3).is_err());
        assert!(
            validate_classified_predicates(
                &[p(true, 99, PredicateValidity::NonNull)],
                Some(2),
                2,
                3
            )
            .is_ok()
        );

        let local = StaticClassification::from_indexed_rules(vec![
            (1, StaticRule::Literal(0, eq, lit.clone())),
            (2, StaticRule::Constant(true)),
        ])
        .unwrap();
        for (req, alt, ok_all, ok_any) in [
            (1, 0, true, false),
            (0, 0, false, false),
            (3, 0, false, false),
            (1, 1, false, true),
            (1, 2, false, false),
        ] {
            assert_eq!(
                validate_partition_filter::<false>(&local, req, alt).is_ok(),
                ok_all
            );
            assert_eq!(
                validate_partition_filter::<true>(&local, req, alt).is_ok(),
                ok_any
            );
        }
        let shifted = StaticClassification::from_indexed_rules(vec![
            (1, StaticRule::Literal(0, eq, lit.clone())),
            (2, StaticRule::NeighborLiteral(nb(0, -1), eq, lit)),
        ])
        .unwrap();
        assert!(validate_partition_filter::<false>(&shifted, 1, 0).is_err());
    }
}
