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

use super::*;
use crate::substrait::schema::to_substrait_named_struct;
use datafusion::arrow::array::Array;

fn contract_plan(
    template: &Plan,
    payload: payload::MatchRecognizeRel,
    input_schema: Option<NamedStruct>,
) -> Plan {
    let mut plan = template.clone();
    plan.relations = plan_for_payload(payload).relations;
    if let Some(input_schema) = input_schema {
        let Some(plan_rel::RelType::Rel(root)) = &mut plan.relations[0].rel_type else {
            panic!("test_case root relation");
        };
        let Some(RelType::ExtensionSingle(extension)) = &mut root.rel_type else {
            panic!("test_case extension relation");
        };
        let Some(RelType::Read(read)) = &mut extension.input.as_mut().unwrap().rel_type
        else {
            panic!("test_case input relation");
        };
        read.base_schema = Some(input_schema);
    }
    plan
}

async fn export_semantic(
    sql: &str,
) -> Result<(SessionContext, Box<Plan>, payload::MatchRecognizeRel)> {
    let ctx = context_with_input().await?;
    let direct = sql_plan(&ctx, sql).await?;
    let exported = to_substrait_plan_with_match_recognize(&direct, &ctx.state())?;
    let semantic = root_payload(&exported)?;
    Ok((ctx, exported, semantic))
}

async fn import_contract(
    state: &SessionState,
    exported: &Plan,
    payload: &payload::MatchRecognizeRel,
) -> Result<LogicalPlan> {
    let plan = contract_plan(exported, payload.clone(), None);
    from_substrait_plan_with_match_recognize(state, &plan).await
}

async fn assert_ambiguous_retained_field(
    state: &SessionState,
    exported: &Plan,
    payload: &payload::MatchRecognizeRel,
) {
    let error = import_contract(state, exported, payload).await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not identify one unambiguous retained field"),
        "{error}"
    );
}

async fn assert_pair_ordinals(
    ctx: &SessionContext,
    exported: &Plan,
    payloads: [&payload::MatchRecognizeRel; 3],
    fields: (u32, u32),
    expected: &[[i64; 2]],
) -> Result<()> {
    let state = ctx.state();
    let baseline = import_contract(&state, exported, payloads[0]).await?;
    let reordered = import_contract(&state, exported, payloads[1]).await?;
    assert_eq!(reordered, baseline);
    let swapped = import_contract(&state, exported, payloads[2]).await?;
    let swapped_expected: Vec<[i64; 2]> = expected.iter().map(|&[a, b]| [b, a]).collect();
    for (plan, want) in [
        (reordered, expected),
        (swapped, swapped_expected.as_slice()),
    ] {
        let mut rows = Vec::new();
        for batch in ctx.execute_logical_plan(plan).await?.collect().await? {
            let i64_col = |idx| {
                batch
                    .column(idx as usize)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("int64 column")
            };
            let (left, right) = (i64_col(fields.0), i64_col(fields.1));
            for row in 0..batch.num_rows() {
                assert!(!left.is_null(row) && !right.is_null(row));
                rows.push([left.value(row), right.value(row)]);
            }
        }
        assert_eq!(rows, want);
    }
    Ok(())
}

#[tokio::test]
async fn prepared_window_output_uses_declared_ordinals() -> Result<()> {
    let (ctx, exported, mut semantic) = export_semantic(
        "SELECT ts FROM t MATCH_RECOGNIZE (
            ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
            DEFINE A AS PREV(ts) < ts AND PREV(price) < price)",
    )
    .await?;
    let [first, second] = semantic.prepared_output_fields.as_slice() else {
        panic!("expected two prepared window outputs");
    };
    let fields = (first.output_field, second.output_field);
    assert_ne!(fields.0, fields.1);
    assert_ne!(first.expression, second.expression);

    let baseline = semantic.clone();
    semantic.prepared_output_fields.reverse();
    let mut swapped = semantic.clone();
    swapped.prepared_output_fields[0].output_field = fields.0;
    swapped.prepared_output_fields[1].output_field = fields.1;
    let payloads = [&baseline, &semantic, &swapped];
    assert_pair_ordinals(&ctx, &exported, payloads, fields, &[[1, 10], [2, 12]]).await?;

    semantic.prepared_output_fields[1].expression =
        semantic.prepared_output_fields[0].expression.clone();
    assert_ambiguous_retained_field(&ctx.state(), &exported, &semantic).await;
    Ok(())
}

#[tokio::test]
async fn equal_volatile_prepared_windows_roundtrip_as_distinct_fields() -> Result<()> {
    let (ctx, exported, semantic) = export_semantic(
        "SELECT ts FROM t MATCH_RECOGNIZE (
            ORDER BY ts ALL ROWS PER MATCH PATTERN (A+)
            DEFINE A AS PREV(RANDOM() + price) <> PREV(RANDOM() + price))",
    )
    .await?;
    let [first, second] = semantic.prepared_output_fields.as_slice() else {
        panic!("expected separate prepared outputs for both volatile windows");
    };
    assert_ne!(first.output_field, second.output_field);
    assert_eq!(first.expression, second.expression);

    let state = ctx.state();
    import_contract(&state, &exported, &semantic).await?;
    from_substrait_plan_with_match_recognize(&state, &exported).await?;
    Ok(())
}

#[tokio::test]
async fn summary_output_fields_reject_omission_and_duplicate_identity() -> Result<()> {
    let (ctx, exported, mut semantic) = export_semantic(
        "SELECT c1, c2 FROM t MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES COUNT(A.*) AS c1, COUNT(B.*) AS c2
            ONE ROW PER MATCH
            PATTERN (A+ B*)
            DEFINE A AS price < 14, B AS price >= 14)",
    )
    .await?;
    let [first, second] = semantic.summary_output_fields.as_slice() else {
        panic!("expected two summary output identities");
    };
    let fields = (first.output_field, second.output_field);
    assert_ne!(fields.0, fields.1);
    assert_ne!(first.filter, second.filter);

    let baseline = semantic.clone();
    semantic.summary_output_fields.reverse();
    let mut swapped = semantic.clone();
    swapped.summary_output_fields[0].output_field = fields.0;
    swapped.summary_output_fields[1].output_field = fields.1;
    let payloads = [&baseline, &semantic, &swapped];
    assert_pair_ordinals(&ctx, &exported, payloads, fields, &[[2, 1]]).await?;

    let state = ctx.state();
    let mut duplicated = semantic.clone();
    let replacement = payload::SummaryOutputField {
        output_field: duplicated.summary_output_fields[1].output_field,
        ..duplicated.summary_output_fields[0].clone()
    };
    duplicated.summary_output_fields[1] = replacement;
    assert_ambiguous_retained_field(&state, &exported, &duplicated).await;

    semantic.summary_output_fields.clear();
    assert_ambiguous_retained_field(&state, &exported, &semantic).await;
    Ok(())
}

#[tokio::test]
async fn colliding_non_volatile_summaries_reject_excess_duplicate_identity() -> Result<()>
{
    let ctx = context_with_input().await?;
    let ordinary = sql_plan(
        &ctx,
        "SELECT s1, s2, s3 FROM t MATCH_RECOGNIZE (
            ORDER BY ts
            MEASURES
                SUM(CASE A.price WHEN 10 THEN 1 ELSE 0 END) AS s1,
                SUM(CASE WHEN A.price = 10 THEN 1 ELSE 0 END) AS s2,
                SUM(CASE WHEN B.price = 14 THEN 1 ELSE 0 END) AS s3
            ONE ROW PER MATCH
            PATTERN (A+ B*)
            DEFINE A AS price < 14, B AS price >= 14)",
    )
    .await?;
    let native = native_one_row_node(&ordinary)?;
    let node = match_recognize_node(&native).expect("native one-row matcher");
    let proj: Vec<_> = node
        .program()
        .selected_match_summaries()
        .iter()
        .enumerate()
        .map(|(i, s)| col(s.column_name()).alias(format!("s{}", i + 1)))
        .collect();
    let direct = LogicalPlanBuilder::from(native).project(proj)?.build()?;
    let state = ctx.state();
    let exported = to_substrait_plan_with_match_recognize(&direct, &state)?;
    let mut semantic = root_payload(&exported)?;
    let [first, second, third] = semantic.summary_output_fields.as_slice() else {
        panic!("expected three summary output identities");
    };
    assert_eq!(first.args, second.args);
    assert_eq!(first.filter, second.filter);
    assert_ne!(first.filter, third.filter);

    import_contract(&state, &exported, &semantic).await?;
    let replacement = payload::SummaryOutputField {
        output_field: semantic.summary_output_fields[2].output_field,
        ..semantic.summary_output_fields[0].clone()
    };
    semantic.summary_output_fields[2] = replacement;
    assert_ambiguous_retained_field(&state, &exported, &semantic).await;
    Ok(())
}

#[tokio::test]
async fn dictionary_struct_names_roundtrip_matcher_passthrough() -> Result<()> {
    let ctx = context_with_input().await?;
    // Keep the dictionary at the matcher boundary with a scalar root output.
    let plan = sql_plan(
        &ctx,
        r#"WITH dictionary_input AS (
            SELECT 1 AS id,
                arrow_cast(named_struct('label', CAST(2 AS BIGINT)),
                    'Dictionary(Int8, Struct("label": non-null Int64))') AS payload
        )
        SELECT COUNT(*) AS n
        FROM dictionary_input MATCH_RECOGNIZE (
            ORDER BY id ALL ROWS PER MATCH PATTERN (A) DEFINE A AS TRUE
        )
        WHERE payload IS NOT NULL"#,
    )
    .await?;
    assert_roundtrip_output(
        &ctx,
        plan,
        &[("n", DataType::Int64, false)],
        &[vec![1_i64.into()]],
    )
    .await
}

#[test]
fn dictionary_output_validates_both_child_nullabilities() -> Result<()> {
    use crate::substrait::schema::output_type_matches;
    use r#type::Nullability::{Nullable, Required, Unspecified};

    let dictionary =
        DataType::Dictionary(Box::new(DataType::Int64), Box::new(DataType::Int64));
    let child = |nullability| {
        Box::new(Type {
            kind: Some(r#type::Kind::I64(r#type::I64 {
                nullability,
                ..Default::default()
            })),
        })
    };
    let matches = |key, value| {
        let wire = Type {
            kind: Some(r#type::Kind::Map(Box::new(r#type::Map {
                key: Some(child(key)),
                value: Some(child(value)),
                nullability: Nullable as i32,
                type_variation_reference: DICTIONARY_MAP_TYPE_VARIATION_REF,
            }))),
        };
        output_type_matches(&dictionary, &dictionary, &wire)
    };
    for valid in [Nullable as i32, Required as i32] {
        assert!(matches(valid, valid)?);
        for invalid in [999, Unspecified as i32] {
            assert!(matches(invalid, valid).is_err());
            assert!(matches(valid, invalid).is_err());
        }
    }
    Ok(())
}

#[tokio::test]
async fn output_contract_checks_recursive_wire_properties() -> Result<()> {
    let structure = |name, nullable| {
        DataType::Struct(vec![Field::new(name, DataType::Int64, nullable)].into())
    };
    let list = |nullable| {
        DataType::List(Arc::new(Field::new(
            "custom_item",
            structure("leaf", true),
            nullable,
        )))
    };
    let map = |nullable| {
        DataType::Map(
            Arc::new(Field::new(
                "custom_entries",
                DataType::Struct(
                    vec![
                        Field::new("custom_key", DataType::Int64, false),
                        Field::new("custom_value", structure("leaf", false), nullable),
                    ]
                    .into(),
                ),
                false,
            )),
            true,
        )
    };
    for (case, actual_type, declared_type, admitted) in [
        (
            "struct nullability",
            structure("leaf", true),
            structure("leaf", false),
            false,
        ),
        (
            "struct name",
            structure("leaf", true),
            structure("other", true),
            false,
        ),
        ("list element nullability", list(false), list(true), false),
        ("map value nullability", map(false), map(true), false),
        (
            "decimal precision",
            DataType::Decimal128(12, 2),
            DataType::Decimal128(13, 2),
            false,
        ),
        (
            "decimal scale",
            DataType::Decimal128(12, 2),
            DataType::Decimal128(12, 3),
            false,
        ),
        (
            "timestamp precision",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
        (
            "timestamp timezone",
            DataType::Timestamp(TimeUnit::Nanosecond, Some("Europe/Paris".into())),
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
        ("string view", DataType::Utf8, DataType::Utf8View, true),
    ] {
        let builder =
            datafusion::execution::SessionStateBuilder::new().with_default_features();
        let ctx = new_match_recognize_context(builder)?;
        let input = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("value", actual_type.clone(), true),
        ]));
        ctx.register_batch("t", RecordBatch::new_empty(Arc::clone(&input)))?;
        for rows in ["ONE ROW PER MATCH", "ALL ROWS PER MATCH"] {
            let direct = sql_plan(
                &ctx,
                &format!(
                    "SELECT * FROM t MATCH_RECOGNIZE (
                ORDER BY ts MEASURES LAST(A.value) AS observed {rows}
                PATTERN (A+) DEFINE A AS true)"
                ),
            )
            .await?;
            let node = match_recognize_node(&direct).expect("test_case matcher");
            let state = ctx.state();
            let exported = to_substrait_plan_with_match_recognize(&direct, &state)?;
            let semantic = root_payload(&exported)?;
            for complete in [false, true] {
                let mut payload = semantic.clone();
                let actual_schema = if complete {
                    payload.semantic_node = false;
                    payload.semantic_node_finalizes_one_row = false;
                    payload.retained_passthrough_input_fields.clear();
                    payload.prepared_output_fields.clear();
                    payload.summary_output_fields.clear();
                    direct.schema()
                } else {
                    node.schema()
                };
                let mut producer = MatchRecognizeSubstraitProducer::new(&state);
                let input_schema = to_substrait_named_struct(
                    &mut producer,
                    &Arc::new(DFSchema::try_from(input.as_ref().clone())?),
                )?;
                payload.output_schema =
                    Some(to_substrait_named_struct(&mut producer, actual_schema)?);
                let valid =
                    contract_plan(&exported, payload.clone(), Some(input_schema.clone()));
                let imported =
                    from_substrait_plan_with_match_recognize(&state, &valid).await?;
                let batches = ctx.execute_logical_plan(imported).await?.collect().await?;
                assert!(batches.iter().all(|batch| batch.num_rows() == 0));

                let mut fields = actual_schema.fields().to_vec();
                let index = fields
                    .iter()
                    .position(|field| field.data_type() == &actual_type)
                    .expect("test_case value output");
                fields[index] = Arc::new(
                    fields[index]
                        .as_ref()
                        .clone()
                        .with_data_type(declared_type.clone()),
                );
                let declared = Arc::new(DFSchema::try_from(Schema::new(fields))?);
                payload.output_schema =
                    Some(to_substrait_named_struct(&mut producer, &declared)?);
                let changed = contract_plan(&exported, payload, Some(input_schema));
                let result =
                    from_substrait_plan_with_match_recognize(&state, &changed).await;
                if admitted {
                    result?;
                } else {
                    let error = result.expect_err(case);
                    let diagnostic = error.to_string();
                    assert!(
                        diagnostic.contains("output schema mismatch")
                            || diagnostic.contains(
                                "does not identify one unambiguous retained field"
                            ),
                        "{case}, {rows}, complete={complete}: {error}"
                    );
                }
            }
        }
    }
    Ok(())
}
