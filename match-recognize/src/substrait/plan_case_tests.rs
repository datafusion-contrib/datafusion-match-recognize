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

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::new_match_recognize_context;
use crate::planning::{
    BoundMatchExpr, DefaultMatchRecognizePlanningContext,
    analyze_match_recognize_requirements,
};
use datafusion::arrow::array::cast::AsArray;
use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DFSchema, DataFusionError, Result, ScalarValue, plan_err};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::extensions::Extensions;
use datafusion_substrait::substrait::proto;
use datafusion_substrait::substrait::proto::expression::RexType;
use datafusion_substrait::substrait::proto::plan_rel;
use datafusion_substrait::substrait::proto::read_rel::{NamedTable, ReadType};
use datafusion_substrait::substrait::proto::rel::RelType;
use datafusion_substrait::substrait::proto::rel_common::EmitKind;
use datafusion_substrait::substrait::proto::r#type;
use datafusion_substrait::substrait::proto::{
    Expression, ExtensionSingleRel, NamedStruct, Plan, PlanRel, ReadRel, Rel, RelCommon,
    Type,
};
use pbjson_types::Any;
use prost::Message;
use serde::Deserialize;
use serde_json::Value;

use crate::substrait::payload;
use crate::substrait::{
    MATCH_RECOGNIZE_TYPE_URL, MatchRecognizeSubstraitConsumer,
    decode_match_recognize_detail, from_substrait_plan_with_match_recognize,
};

const TEST_PLAN_ROOT: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/test_plans/extension_v0");

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanManifest {
    manifest_version: u32,
    tables: Vec<TableSpec>,
    cases: Vec<SqlTestCase>,
}

#[derive(Debug, Deserialize)]
struct SqlTestCase {
    id: String,
    #[serde(rename = "title")]
    _title: String,
    plan_path: String,
    expected_type_urls: Vec<String>,
    #[serde(default)]
    tables: Vec<TableSpec>,
    #[serde(flatten)]
    expectation: PlanExpectation,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum PlanExpectation {
    Positive {
        expected_schema: Vec<FieldSpec>,
        expected_rows: ExpectedRows,
    },
    Negative {
        expected_error: ExpectedError,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TableSpec {
    name: String,
    schema: Vec<FieldSpec>,
    rows: Vec<Vec<Value>>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct FieldSpec {
    name: String,
    #[serde(rename = "type")]
    data_type: TypeSpec,
    #[serde(default = "default_true")]
    nullable: bool,
}

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum TypeSpec {
    Bool,
    I64,
    Utf8,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectedRows {
    order: RowOrder,
    rows: Vec<Vec<Value>>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum RowOrder {
    Strict,
    Unordered,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectedError {
    stage: ErrorStage,
    contains: Vec<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ErrorStage {
    Import,
    Execution,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanSpec {
    input: InputRelCase,
    extension: ExtensionCase,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InputRelCase {
    table: String,
    schema: Vec<FieldSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtensionCase {
    #[serde(default = "default_true")]
    input: bool,
    #[serde(default)]
    common_emit: bool,
    detail: Option<DetailCase>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DetailCase {
    #[serde(default = "default_type_url")]
    type_url: String,
    payload: Option<PayloadCase>,
}

fn default_type_url() -> String {
    MATCH_RECOGNIZE_TYPE_URL.to_string()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PayloadCase {
    schema_version: Option<u32>,
    #[serde(default)]
    required_features: Vec<String>,
    #[serde(default)]
    partition_expressions: Vec<ExprSpec>,
    #[serde(default)]
    sorts: Vec<SortSpec>,
    rows_per_match: Option<RowsPerMatchSpec>,
    after_match_skip: Option<AfterMatchSkipCase>,
    pattern: Option<PatternSpec>,
    #[serde(default)]
    symbols: Vec<String>,
    #[serde(default)]
    definitions: Vec<DefinitionCase>,
    #[serde(default)]
    measures: Vec<MeasureCase>,
    output_schema: Option<Vec<FieldSpec>>,
    output_contract: Option<OutputContractHarness>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SortSpec {
    expr: ExprSpec,
    direction: SortDirectionSpec,
    null_ordering: NullOrderingSpec,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DefinitionCase {
    symbol: String,
    predicate: ExprSpec,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasureCase {
    name: Option<String>,
    expr: ExprSpec,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum RowsPerMatchSpec {
    OneRow = payload::RowsPerMatch::OneRow as i32,
    AllRowsShowEmpty = payload::RowsPerMatch::AllRowsShowEmpty as i32,
    AllRowsOmitEmpty = payload::RowsPerMatch::AllRowsOmitEmpty as i32,
    AllRowsWithUnmatched = payload::RowsPerMatch::AllRowsWithUnmatched as i32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AfterMatchSkipCase {
    kind: AfterMatchSkipKindSpec,
    #[serde(default)]
    symbol: String,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum AfterMatchSkipKindSpec {
    PastLastRow = payload::AfterMatchSkipKind::PastLastRow as i32,
    ToNextRow = payload::AfterMatchSkipKind::ToNextRow as i32,
    ToFirst = payload::AfterMatchSkipKind::ToFirst as i32,
    ToLast = payload::AfterMatchSkipKind::ToLast as i32,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum SortDirectionSpec {
    Asc = payload::SortDirection::Asc as i32,
    Desc = payload::SortDirection::Desc as i32,
    Unspecified = payload::SortDirection::Unspecified as i32,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum NullOrderingSpec {
    First = payload::NullOrdering::First as i32,
    Last = payload::NullOrdering::Last as i32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum OutputContractHarness {
    Derived,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
enum PatternSpec {
    AnchorStart,
    AnchorEnd,
    Symbol {
        name: String,
    },
    Exclude {
        name: String,
    },
    Permute {
        symbols: Vec<String>,
    },
    Concat {
        patterns: Vec<PatternSpec>,
    },
    Alternation {
        patterns: Vec<PatternSpec>,
    },
    Group {
        pattern: Box<PatternSpec>,
    },
    Repeat {
        pattern: Box<PatternSpec>,
        quantifier: RepetitionSpec,
    },
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum RepetitionSpec {
    ZeroOrMore = payload::RepetitionQuantifier::ZeroOrMore as i32,
    OneOrMore = payload::RepetitionQuantifier::OneOrMore as i32,
    AtMostOne = payload::RepetitionQuantifier::AtMostOne as i32,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
enum ExprSpec {
    InputField {
        index: u32,
    },
    PatternField {
        symbol: String,
        input_field: Option<u32>,
    },
    Metadata {
        function: MetadataSpec,
    },
    Navigation {
        function: NavigationSpec,
        expr: Box<ExprSpec>,
        offset: Option<Box<ExprSpec>>,
        default: Option<Box<ExprSpec>>,
    },
    Aggregate {
        name: String,
        #[serde(default)]
        args: Vec<ExprSpec>,
        wildcard_symbol: Option<String>,
    },
    Literal {
        value: LiteralSpec,
    },
    Binary {
        left: Box<ExprSpec>,
        op: BinaryOperatorSpec,
        right: Box<ExprSpec>,
    },
    Predicate {
        predicate: PredicateHarness,
        expr: Box<ExprSpec>,
    },
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum MetadataSpec {
    Classifier = payload::MetadataFunction::Classifier as i32,
    MatchNumber = payload::MetadataFunction::MatchNumber as i32,
    MatchSequenceNumber = payload::MetadataFunction::MatchSequenceNumber as i32,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum NavigationSpec {
    First = payload::NavigationKind::First as i32,
    Last = payload::NavigationKind::Last as i32,
    Prev = payload::NavigationKind::Prev as i32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum LiteralSpec {
    Bool(bool),
    I64(i64),
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
enum BinaryOperatorSpec {
    Eq = payload::BinaryOperator::Eq as i32,
    Lt = payload::BinaryOperator::Lt as i32,
    Gt = payload::BinaryOperator::Gt as i32,
    GtEq = payload::BinaryOperator::GtEq as i32,
    Plus = payload::BinaryOperator::Plus as i32,
    And = payload::BinaryOperator::And as i32,
    Or = payload::BinaryOperator::Or as i32,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[repr(i32)]
enum PredicateHarness {
    #[serde(rename = "is_null")]
    Null = payload::PredicateKind::IsNull as i32,
}

#[test]
fn structured_expression_export_is_rejected() {
    let state = SessionContext::new().state();
    let mut producer = crate::substrait::MatchRecognizeSubstraitProducer::new(&state);
    let schema = Arc::new(
        DFSchema::try_from(Schema::new(vec![Field::new(
            "public_value",
            DataType::Utf8,
            false,
        )]))
        .unwrap(),
    );
    let text = BoundMatchExpr::Literal(ScalarValue::Utf8(Some("x".to_string())));
    let supported = BoundMatchExpr::InputColumn(datafusion::common::Column::from_name(
        "public_value",
    ));
    assert_eq!(
        crate::substrait::producer::encode_source_expr(
            &mut producer,
            &schema,
            &supported
        )
        .unwrap(),
        payload::SourceExpression {
            kind: Some(payload::source_expression::Kind::InputField(0))
        }
    );
    let encoded_text =
        crate::substrait::producer::encode_source_expr(&mut producer, &schema, &text)
            .unwrap();
    for (similar, escape_char) in [(false, Some('!')), (true, None)] {
        let like_expr = BoundMatchExpr::Like {
            negated: true,
            expr: Box::new(supported.clone()),
            pattern: Box::new(text.clone()),
            escape_char,
            case_insensitive: !similar,
            similar,
        };
        assert_eq!(
            crate::substrait::producer::encode_source_expr(
                &mut producer,
                &schema,
                &like_expr
            )
            .unwrap(),
            payload::SourceExpression {
                kind: Some(payload::source_expression::Kind::Like(payload::LikeExpr {
                    negated: true,
                    expr: Some(Box::new(payload::SourceExpression {
                        kind: Some(payload::source_expression::Kind::InputField(0)),
                    })),
                    pattern: Some(Box::new(encoded_text.clone())),
                    escape_char: escape_char.map(|ch| ch.to_string()),
                    case_insensitive: !similar,
                    similar,
                }))
            }
        );
    }
    for (expr, expected) in [
        (
            BoundMatchExpr::Like {
                negated: false,
                expr: Box::new(text.clone()),
                pattern: Box::new(text.clone()),
                escape_char: None,
                case_insensitive: true,
                similar: true,
            },
            "case-insensitive SIMILAR TO",
        ),
        (
            BoundMatchExpr::Binary {
                left: Box::new(text.clone()),
                op: datafusion::logical_expr::Operator::BitwiseAnd,
                right: Box::new(text),
            },
            "binary operator BitwiseAnd",
        ),
    ] {
        let error =
            crate::substrait::producer::encode_source_expr(&mut producer, &schema, &expr)
                .unwrap_err();
        assert!(
            matches!(error, DataFusionError::Plan(ref message)
            if message == &format!("MATCH_RECOGNIZE Substrait export does not support {expected}")),
            "{error}"
        );
    }
}

#[tokio::test]
async fn extension_v0_manifest_test_cases_import_and_execute() -> Result<()> {
    let manifest = load_manifest()?;
    assert_eq!(manifest.manifest_version, 1);
    validate_manifest_plan_coverage(&manifest)?;
    for case in &manifest.cases {
        let test_case = load_plan_case(case)?;
        let plan = compile_plan_spec(&test_case, &case.expected_type_urls);
        let ctx = context_for_case(case, &manifest.tables)?;
        match &case.expectation {
            PlanExpectation::Positive {
                expected_schema,
                expected_rows,
            } => {
                validate_positive_define_requirement(
                    case,
                    &test_case.input.schema,
                    &ctx,
                    &plan,
                )
                .await?;
                run_positive_case(case, &ctx, &plan, expected_schema, expected_rows)
                    .await?;
            }
            PlanExpectation::Negative { expected_error } => {
                run_negative_case(case, &ctx, &plan, expected_error).await;
            }
        }
    }
    Ok(())
}

/// Compare the pinned wire declaration with independent semantic analysis.
async fn validate_positive_define_requirement(
    case: &SqlTestCase,
    input_fields: &[FieldSpec],
    ctx: &SessionContext,
    plan: &Plan,
) -> Result<()> {
    let extension = extension_single_rel(plan)?;
    let extensions = Extensions::try_from(&plan.extensions)?;
    let state = ctx.state();
    let consumer = MatchRecognizeSubstraitConsumer::new(&extensions, &state);
    let schema = df_schema_from_fields(input_fields)?;
    let decoded = decode_match_recognize_detail(
        &consumer,
        extension
            .detail
            .as_ref()
            .expect("positive test_case has detail"),
        &schema,
    )
    .await?;
    let input = datafusion::logical_expr::LogicalPlan::EmptyRelation(
        datafusion::logical_expr::EmptyRelation {
            produce_one_row: false,
            schema: Arc::new(schema),
        },
    );
    let mut context = DefaultMatchRecognizePlanningContext::new();
    let requirements = analyze_match_recognize_requirements(
        &mut context,
        &input,
        &decoded.spec,
        decoded.capabilities,
    )?;
    assert_eq!(
        requirements.requires_match_aware_defines(),
        decoded.declares_match_aware_defines,
        "test_case {} match-aware DEFINE wire declaration disagrees with semantic analysis",
        case.id,
    );
    Ok(())
}

async fn run_positive_case(
    case: &SqlTestCase,
    ctx: &SessionContext,
    plan: &Plan,
    expected_schema: &[FieldSpec],
    expected: &ExpectedRows,
) -> Result<()> {
    let imported = from_substrait_plan_with_match_recognize(&ctx.state(), plan)
        .await
        .map_err(|err| DataFusionError::Plan(format!("test_case {}: {err}", case.id)))?;
    assert_schema(&case.id, expected_schema, imported.schema().as_ref());
    let batches = ctx.execute_logical_plan(imported).await?.collect().await?;
    let actual_rows = batches_to_json_rows(expected_schema, &batches)?;
    match expected.order {
        RowOrder::Strict => {
            assert_eq!(actual_rows, expected.rows, "test_case {}", case.id);
        }
        RowOrder::Unordered => {
            assert_eq!(
                sorted_json_rows(&actual_rows)?,
                sorted_json_rows(&expected.rows)?,
                "test_case {}",
                case.id
            );
        }
    }
    Ok(())
}

async fn run_negative_case(
    case: &SqlTestCase,
    ctx: &SessionContext,
    plan: &Plan,
    expected: &ExpectedError,
) {
    // Observe rejection through the complete-plan importer used by integrations.
    let (stage, err) =
        match from_substrait_plan_with_match_recognize(&ctx.state(), plan).await {
            Err(err) => (ErrorStage::Import, err),
            Ok(imported) => {
                let err = match ctx.execute_logical_plan(imported).await {
                    Ok(frame) => frame
                        .collect()
                        .await
                        .expect_err("negative test_case should fail"),
                    Err(err) => err,
                };
                (ErrorStage::Execution, err)
            }
        };
    assert_eq!(
        stage, expected.stage,
        "test_case {} failed at unexpected stage with error: {}",
        case.id, err
    );
    let message = err.to_string();
    for expected_substring in &expected.contains {
        assert!(
            message.contains(expected_substring),
            "test_case {} error did not contain {:?}: {}",
            case.id,
            expected_substring,
            message
        );
    }
}

fn load_manifest() -> Result<PlanManifest> {
    let path = Path::new(TEST_PLAN_ROOT).join("manifest.json");
    let content = fs::read_to_string(path)?;
    serde_json::from_str(&content)
        .map_err(|err| DataFusionError::Plan(format!("manifest parse error: {err}")))
}

fn validate_manifest_plan_coverage(manifest: &PlanManifest) -> Result<()> {
    let declared = manifest
        .cases
        .iter()
        .map(|case| case.plan_path.clone())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        declared.len(),
        manifest.cases.len(),
        "duplicate manifest plan_path"
    );
    let discovered = test_case_json_files(Path::new(TEST_PLAN_ROOT))?
        .into_iter()
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".mrplan.json")
        })
        .map(|path| {
            path.strip_prefix(TEST_PLAN_ROOT)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(
        declared, discovered,
        "every wire test_case must execute through the manifest"
    );
    Ok(())
}

fn context_for_case(
    case: &SqlTestCase,
    manifest_tables: &[TableSpec],
) -> Result<SessionContext> {
    let config = SessionConfig::new().with_target_partitions(1);
    let builder = datafusion::execution::SessionStateBuilder::new()
        .with_default_features()
        .with_config(config);
    let ctx = new_match_recognize_context(builder)?;

    let tables = if case.tables.is_empty() {
        manifest_tables
    } else {
        case.tables.as_slice()
    };

    for table in tables {
        ctx.register_batch(&table.name, table_to_batch(table)?)?;
    }
    Ok(ctx)
}

fn load_plan_case(case: &SqlTestCase) -> Result<PlanSpec> {
    let path = Path::new(TEST_PLAN_ROOT).join(&case.plan_path);
    let content = fs::read_to_string(&path)?;
    serde_json::from_str(&content).map_err(|err| {
        DataFusionError::Plan(format!("{} parse error: {err}", path.display()))
    })
}

fn compile_plan_spec(test_case: &PlanSpec, expected_type_urls: &[String]) -> Plan {
    let input = if test_case.extension.input {
        Some(Box::new(read_rel(&test_case.input)))
    } else {
        None
    };
    let detail = test_case.extension.detail.as_ref().map(compile_detail);
    let common = if test_case.extension.common_emit {
        Some(RelCommon {
            emit_kind: Some(EmitKind::Emit(proto::rel_common::Emit {
                output_mapping: vec![0],
            })),
            ..Default::default()
        })
    } else {
        None
    };

    Plan {
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Rel(Rel {
                rel_type: Some(RelType::ExtensionSingle(Box::new(ExtensionSingleRel {
                    common,
                    input,
                    detail,
                }))),
            })),
        }],
        expected_type_urls: expected_type_urls.to_vec(),
        ..Default::default()
    }
}

fn extension_single_rel(plan: &Plan) -> Result<&ExtensionSingleRel> {
    let rel = plan
        .relations
        .first()
        .and_then(|plan_rel| plan_rel.rel_type.as_ref())
        .and_then(|rel_type| match rel_type {
            plan_rel::RelType::Rel(rel) => rel.rel_type.as_ref(),
            plan_rel::RelType::Root(root) => root.input.as_ref()?.rel_type.as_ref(),
        })
        .ok_or_else(|| {
            DataFusionError::Plan(
                "test_case plan must contain one ExtensionSingleRel".to_string(),
            )
        })?;
    match rel {
        RelType::ExtensionSingle(extension) => Ok(extension),
        other => plan_err!("test_case plan root is not ExtensionSingleRel: {other:?}"),
    }
}

fn df_schema_from_fields(fields: &[FieldSpec]) -> Result<DFSchema> {
    DFSchema::try_from(arrow_schema_from_fields(fields))
}

fn arrow_schema_from_fields(fields: &[FieldSpec]) -> Schema {
    let fields = fields
        .iter()
        .map(|field| Field::new(&field.name, arrow_type(field.data_type), field.nullable))
        .collect::<Vec<_>>();
    Schema::new(fields)
}

fn read_rel(input: &InputRelCase) -> Rel {
    Rel {
        rel_type: Some(RelType::Read(Box::new(ReadRel {
            common: None,
            base_schema: Some(named_struct(&input.schema)),
            filter: None,
            best_effort_filter: None,
            projection: None,
            advanced_extension: None,
            read_type: Some(ReadType::NamedTable(NamedTable {
                names: vec![input.table.clone()],
                advanced_extension: None,
            })),
        }))),
    }
}

fn compile_detail(detail: &DetailCase) -> Any {
    let payload = detail
        .payload
        .as_ref()
        .map(|payload| compile_payload(payload).encode_to_vec())
        .unwrap_or_default();
    Any {
        type_url: detail.type_url.clone(),
        value: payload.into(),
    }
}

fn compile_payload(payload: &PayloadCase) -> payload::MatchRecognizeRel {
    payload::MatchRecognizeRel {
        schema_version: payload.schema_version,
        required_features: payload.required_features.clone(),
        partition_expressions: payload
            .partition_expressions
            .iter()
            .map(compile_expr)
            .collect(),
        sorts: payload
            .sorts
            .iter()
            .map(|sort| payload::SourceSortExpr {
                expr: Some(compile_expr(&sort.expr)),
                direction: sort.direction as i32,
                null_ordering: sort.null_ordering as i32,
            })
            .collect(),
        rows_per_match: payload
            .rows_per_match
            .map_or(payload::RowsPerMatch::Unspecified as i32, |rows| {
                rows as i32
            }),
        after_match_skip: payload.after_match_skip.as_ref().map(|skip| {
            payload::AfterMatchSkip {
                kind: skip.kind as i32,
                symbol: skip.symbol.clone(),
            }
        }),
        pattern: payload.pattern.as_ref().map(compile_pattern),
        symbols: payload.symbols.clone(),
        definitions: payload
            .definitions
            .iter()
            .map(|definition| payload::PatternDefinition {
                symbol: definition.symbol.clone(),
                predicate: Some(compile_expr(&definition.predicate)),
            })
            .collect(),
        measures: payload
            .measures
            .iter()
            .map(|measure| payload::RowPatternMeasure {
                name: measure.name.clone(),
                expression: Some(compile_expr(&measure.expr)),
            })
            .collect(),
        output_schema: payload
            .output_schema
            .as_ref()
            .map(|schema| named_struct(schema)),
        output_contract: payload.output_contract.as_ref().map(
            |OutputContractHarness::Derived| payload::OutputContract {
                kind: Some(payload::output_contract::Kind::Derived(
                    payload::DerivedOutput {},
                )),
            },
        ),
        semantic_node: false,
        semantic_node_finalizes_one_row: false,
        retained_passthrough_input_fields: Vec::new(),
        prepared_output_fields: Vec::new(),
        summary_output_fields: Vec::new(),
    }
}

fn compile_expr(expr: &ExprSpec) -> payload::SourceExpression {
    use payload::source_expression::Kind;
    let kind = match expr {
        ExprSpec::InputField { index } => Kind::InputField(*index),
        ExprSpec::PatternField {
            symbol,
            input_field,
        } => Kind::PatternField(payload::PatternFieldRef {
            symbol: symbol.clone(),
            input_field: *input_field,
        }),
        ExprSpec::Metadata { function } => Kind::Metadata(*function as i32),
        ExprSpec::Navigation {
            function,
            expr,
            offset,
            default,
        } => Kind::Navigation(payload::NavigationFunction {
            kind: *function as i32,
            expr: Some(Box::new(compile_expr(expr))),
            offset: offset.as_ref().map(|expr| Box::new(compile_expr(expr))),
            default: default.as_ref().map(|expr| Box::new(compile_expr(expr))),
        }),
        ExprSpec::Aggregate {
            name,
            args,
            wildcard_symbol,
        } => Kind::Aggregate(payload::AggregateCall {
            name: name.clone(),
            args: args.iter().map(compile_expr).collect(),
            distinct: false,
            filter: None,
            order_by: Vec::new(),
            null_treatment: payload::NullTreatment::Unspecified as i32,
            wildcard_symbol: wildcard_symbol.clone(),
        }),
        ExprSpec::Literal { value } => Kind::InputExpression(literal_expr(value)),
        ExprSpec::Binary { left, op, right } => Kind::Binary(payload::BinaryExpr {
            left: Some(Box::new(compile_expr(left))),
            op: *op as i32,
            right: Some(Box::new(compile_expr(right))),
        }),
        ExprSpec::Predicate { predicate, expr } => {
            Kind::Predicate(payload::PredicateExpr {
                kind: *predicate as i32,
                expr: Some(Box::new(compile_expr(expr))),
            })
        }
    };
    payload::SourceExpression { kind: Some(kind) }
}

fn literal_expr(value: &LiteralSpec) -> Expression {
    let literal_type = match value {
        LiteralSpec::Bool(value) => {
            proto::expression::literal::LiteralType::Boolean(*value)
        }
        LiteralSpec::I64(value) => proto::expression::literal::LiteralType::I64(*value),
    };
    Expression {
        rex_type: Some(RexType::Literal(proto::expression::Literal {
            literal_type: Some(literal_type),
            nullable: true,
            type_variation_reference: 0,
        })),
    }
}

fn compile_pattern(pattern: &PatternSpec) -> payload::RowPattern {
    use payload::row_pattern::Kind;
    let kind = match pattern {
        PatternSpec::AnchorStart => Kind::Symbol(payload::PatternSymbol::Start as i32),
        PatternSpec::AnchorEnd => Kind::Symbol(payload::PatternSymbol::End as i32),
        PatternSpec::Symbol { name } => {
            Kind::NamedSymbol(payload::NamedSymbol { name: name.clone() })
        }
        PatternSpec::Exclude { name } => {
            Kind::Exclude(payload::NamedSymbol { name: name.clone() })
        }
        PatternSpec::Permute { symbols } => Kind::Permute(payload::SymbolList {
            names: symbols.clone(),
        }),
        PatternSpec::Concat { patterns } => Kind::List(payload::PatternList {
            kind: payload::PatternListKind::Concat as i32,
            patterns: patterns.iter().map(compile_pattern).collect(),
        }),
        PatternSpec::Alternation { patterns } => Kind::List(payload::PatternList {
            kind: payload::PatternListKind::Alternation as i32,
            patterns: patterns.iter().map(compile_pattern).collect(),
        }),
        PatternSpec::Group { pattern } => Kind::Group(Box::new(compile_pattern(pattern))),
        PatternSpec::Repeat {
            pattern,
            quantifier,
        } => Kind::Repetition(payload::PatternRepetition {
            pattern: Some(Box::new(compile_pattern(pattern))),
            quantifier: *quantifier as i32,
            lower: 0,
            upper: 0,
        }),
    };
    payload::RowPattern { kind: Some(kind) }
}

fn named_struct(fields: &[FieldSpec]) -> NamedStruct {
    NamedStruct {
        names: fields.iter().map(|field| field.name.clone()).collect(),
        r#struct: Some(r#type::Struct {
            types: fields
                .iter()
                .map(|field| proto_type(&field.data_type, field.nullable))
                .collect(),
            nullability: r#type::Nullability::Nullable as i32,
            type_variation_reference: 0,
        }),
    }
}

fn proto_type(data_type: &TypeSpec, nullable: bool) -> Type {
    let nullability = if nullable {
        r#type::Nullability::Nullable as i32
    } else {
        r#type::Nullability::Required as i32
    };
    let kind = match data_type {
        TypeSpec::Bool => r#type::Kind::Bool(r#type::Boolean {
            type_variation_reference: 0,
            nullability,
        }),
        TypeSpec::I64 => r#type::Kind::I64(r#type::I64 {
            type_variation_reference: 0,
            nullability,
        }),
        TypeSpec::Utf8 => r#type::Kind::String(r#type::String {
            type_variation_reference: 0,
            nullability,
        }),
    };
    Type { kind: Some(kind) }
}

fn arrow_type(data_type: TypeSpec) -> DataType {
    match data_type {
        TypeSpec::Bool => DataType::Boolean,
        TypeSpec::I64 => DataType::Int64,
        TypeSpec::Utf8 => DataType::Utf8,
    }
}

fn table_to_batch(table: &TableSpec) -> Result<RecordBatch> {
    validate_json_rows(&table.name, "table rows", &table.schema, &table.rows)?;
    let schema = Arc::new(arrow_schema_from_fields(&table.schema));
    let columns = table
        .schema
        .iter()
        .enumerate()
        .map(|(index, field)| column_array(field, &table.rows, index))
        .collect();
    RecordBatch::try_new(schema, columns).map_err(DataFusionError::from)
}

fn column_array(field: &FieldSpec, rows: &[Vec<Value>], index: usize) -> ArrayRef {
    // table_to_batch has already checked every cell's width, type and nullability.
    let values = rows.iter().map(|row| &row[index]);
    match field.data_type {
        TypeSpec::Bool => Arc::new(BooleanArray::from(
            values.map(Value::as_bool).collect::<Vec<_>>(),
        )),
        TypeSpec::I64 => Arc::new(Int64Array::from(
            values.map(Value::as_i64).collect::<Vec<_>>(),
        )),
        TypeSpec::Utf8 => Arc::new(StringArray::from(
            values.map(Value::as_str).collect::<Vec<_>>(),
        )),
    }
}

fn assert_schema(case_id: &str, expected: &[FieldSpec], actual: &DFSchema) {
    let actual_fields = actual
        .fields()
        .iter()
        .map(|field| (field.name(), field.data_type().clone(), field.is_nullable()))
        .collect::<Vec<_>>();
    let expected_fields = expected
        .iter()
        .map(|field| (&field.name, arrow_type(field.data_type), field.nullable))
        .collect::<Vec<_>>();
    assert_eq!(
        actual_fields, expected_fields,
        "test_case {case_id} schema names, types and nullability"
    );
}

fn batches_to_json_rows(
    schema: &[FieldSpec],
    batches: &[RecordBatch],
) -> Result<Vec<Vec<Value>>> {
    let mut rows = Vec::new();
    for batch in batches {
        for row_index in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(schema.len());
            for (column_index, field) in schema.iter().enumerate() {
                let array = batch.column(column_index);
                row.push(array_value_to_json(array, field.data_type, row_index)?);
            }
            rows.push(row);
        }
    }
    Ok(rows)
}

fn array_value_to_json(
    array: &ArrayRef,
    data_type: TypeSpec,
    row: usize,
) -> Result<Value> {
    if array.is_null(row) {
        return Ok(Value::Null);
    }
    Ok(match data_type {
        TypeSpec::Bool => array.as_boolean().value(row).into(),
        TypeSpec::I64 => array.as_primitive::<Int64Type>().value(row).into(),
        TypeSpec::Utf8 => array.as_string::<i32>().value(row).into(),
    })
}

fn validate_json_rows(
    owner: &str,
    label: &str,
    schema: &[FieldSpec],
    rows: &[Vec<Value>],
) -> Result<()> {
    for (row_index, row) in rows.iter().enumerate() {
        if row.len() != schema.len() {
            return plan_err!(
                "{} {} row {} has width {}, expected {}",
                owner,
                label,
                row_index,
                row.len(),
                schema.len()
            );
        }
        for (column_index, (value, field)) in row.iter().zip(schema.iter()).enumerate() {
            if value.is_null() {
                if !field.nullable {
                    return plan_err!(
                        "{} {} row {} column {} ({}) is null but field is not nullable",
                        owner,
                        label,
                        row_index,
                        column_index,
                        field.name
                    );
                }
                continue;
            }
            let valid = match field.data_type {
                TypeSpec::Bool => value.is_boolean(),
                TypeSpec::I64 => value.as_i64().is_some(),
                TypeSpec::Utf8 => value.is_string(),
            };
            if !valid {
                return plan_err!(
                    "{} {} row {} column {} ({}) has invalid value {:?} for {:?}",
                    owner,
                    label,
                    row_index,
                    column_index,
                    field.name,
                    value,
                    field.data_type
                );
            }
        }
    }
    Ok(())
}

fn sorted_json_rows(rows: &[Vec<Value>]) -> Result<Vec<String>> {
    let mut sorted = rows
        .iter()
        .map(serde_json::to_string)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|err| DataFusionError::Plan(err.to_string()))?;
    sorted.sort();
    Ok(sorted)
}

fn test_case_json_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    collect_json_files(root, &mut out)?;
    Ok(out)
}

fn collect_json_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_json_files(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "json") {
            out.push(path);
        }
    }
    Ok(())
}
