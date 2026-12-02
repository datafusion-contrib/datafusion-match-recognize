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

//! Exports a DataFusion `MATCH_RECOGNIZE` plan with this package's protobuf
//! extension message.

use super::schema::{to_substrait_cast_type, to_substrait_named_struct};
use super::*;
use crate::core::{
    MatchMetadataColumn, classifier_bits_arrow_fields, classifier_bits_col_name,
};
use datafusion::arrow::datatypes::FieldRef;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::functions::unicode::substr::SubstrFunc;
use datafusion_substrait::logical_plan::producer::{
    DefaultSubstraitLambdaProducer, from_literal, from_scalar_function,
    lambda_parameters_map,
};
use std::collections::HashMap;

/// Substrait producer that exports logical `MatchRecognize` nodes.
///
/// Most callers should use [`to_substrait_plan_with_match_recognize`]. This
/// type is public for advanced integrations that need to customize the
/// producer while preserving the validated source specification and the
/// current input of each matcher node.
pub struct MatchRecognizeSubstraitProducer<'a> {
    extensions: Extensions,
    serializer_registry: &'a dyn SerializerRegistry,
    emitted_match_recognize: bool,
    preserve_substring_binding: bool,
    outer_schemas: Vec<DFSchemaRef>,
    lambda_producer: DefaultSubstraitLambdaProducer,
}

impl<'a> MatchRecognizeSubstraitProducer<'a> {
    /// Create a producer that resolves ordinary extension nodes through
    /// `state`'s serializer registry.
    ///
    /// This preserves the built-in substring binding when serializing
    /// individual expressions or inputs for a matcher extension.
    pub fn new(state: &'a SessionState) -> Self {
        Self {
            extensions: Extensions::default(),
            serializer_registry: state.serializer_registry().as_ref(),
            emitted_match_recognize: false,
            preserve_substring_binding: true,
            outer_schemas: Vec::new(),
            lambda_producer: DefaultSubstraitLambdaProducer::new(),
        }
    }

    /// Return whether this producer has emitted at least one
    /// `MATCH_RECOGNIZE` extension relation.
    pub fn emitted_match_recognize(&self) -> bool {
        self.emitted_match_recognize
    }
}

impl SubstraitProducer for MatchRecognizeSubstraitProducer<'_> {
    fn register_function(&mut self, signature: String) -> u32 {
        if self.preserve_substring_binding && signature.eq_ignore_ascii_case("substr") {
            // DataFusion lowercases function names before mapping "substr" to
            // "substring". Keep the exact registry key for each spelling.
            let functions = &mut self.extensions.functions;
            if let Some((anchor, _)) =
                functions.iter().find(|(_, name)| *name == &signature)
            {
                return *anchor;
            }
            let anchor = functions.len() as u32;
            functions.insert(anchor, signature);
            return anchor;
        }
        self.extensions.register_function(&signature)
    }

    fn register_type(&mut self, name: String) -> u32 {
        self.extensions.register_type(&name)
    }

    fn get_extensions(self) -> Extensions {
        self.extensions
    }

    fn handle_plan(&mut self, plan: &LogicalPlan) -> Result<Box<Rel>> {
        to_substrait_rel(self, plan)
    }

    fn push_outer_schema(&mut self, schema: DFSchemaRef) {
        self.outer_schemas.push(schema);
    }

    fn pop_outer_schema(&mut self) {
        self.outer_schemas.pop();
    }

    fn get_outer_schema(&self, steps_out: usize) -> Option<DFSchemaRef> {
        self.outer_schemas
            .len()
            .checked_sub(steps_out)
            .and_then(|index| self.outer_schemas.get(index).cloned())
    }

    fn push_lambda_parameters(&mut self, parameters: Vec<FieldRef>) -> Result<()> {
        let parameters = lambda_parameters_map(self, parameters)?;
        self.lambda_producer.push_lambda_parameters(parameters);
        Ok(())
    }

    fn pop_lambda_parameters(&mut self) -> Result<()> {
        self.lambda_producer.pop_lambda_parameters()
    }

    fn lambda_variable(&self, name: &str) -> Result<(u32, i32)> {
        self.lambda_producer.lambda_variable(name)
    }

    fn lambda_parameter_type(&self, name: &str) -> Result<proto::Type> {
        self.lambda_producer.lambda_parameter_type(name)
    }

    fn handle_literal(&mut self, value: &ScalarValue) -> Result<proto::Expression> {
        if let ScalarValue::Date64(millis) = value {
            // Substrait date literals have day precision. An integer cast also
            // preserves negative milliseconds and non-midnight defaults in
            // ordinary aggregate expressions surrounding the matcher.
            let expression = Expr::Cast(expr::Cast::new(
                Box::new(Expr::Literal(ScalarValue::Int64(*millis), None)),
                DataType::Date64,
            ));
            return self.handle_expr(&expression, &Arc::new(DFSchema::empty()));
        }
        from_literal(self, value)
    }

    fn handle_scalar_function(
        &mut self,
        scalar_fn: &expr::ScalarFunction,
        schema: &DFSchemaRef,
    ) -> Result<proto::Expression> {
        // The consumer binds this wire name directly to the builtin.
        let name = scalar_fn.func.name();
        if name.eq_ignore_ascii_case(BUILTIN_SUBSTRING_NAME) {
            return plan_err!(
                "Cannot export scalar UDF '{name}': '{BUILTIN_SUBSTRING_NAME}' is reserved for builtin SUBSTRING"
            );
        }
        let mut expression = from_scalar_function(self, scalar_fn, schema)?;
        // Matcher inputs and surrounding expressions use the same binding.
        if self.preserve_substring_binding
            && scalar_fn
                .func
                .inner()
                .downcast_ref::<SubstrFunc>()
                .is_some()
            && let Some(proto::expression::RexType::ScalarFunction(function)) =
                &mut expression.rex_type
        {
            function.function_reference =
                self.register_function(BUILTIN_SUBSTRING_NAME.to_string());
        }
        Ok(expression)
    }

    fn handle_window_function(
        &mut self,
        window_fn: &expr::WindowFunction,
        schema: &DFSchemaRef,
    ) -> Result<proto::Expression> {
        window::encode_window_function(self, window_fn, schema)
    }

    fn handle_extension(&mut self, plan: &Extension) -> Result<Box<Rel>> {
        if let Some(node) = plan.node.as_any().downcast_ref::<MatchRecognize>() {
            let export = export_input(node)?;
            let input = self.handle_plan(&export)?;
            let detail = encode_detail_with_schema(self, node, export.schema())?;
            self.emitted_match_recognize = true;
            return Ok(Box::new(Rel {
                rel_type: Some(RelType::ExtensionSingle(Box::new(ExtensionSingleRel {
                    common: None,
                    input: Some(input),
                    detail: Some(detail),
                }))),
            }));
        }

        let extension_bytes = self
            .serializer_registry
            .serialize_logical_plan(plan.node.as_ref())?;
        let detail = Any {
            type_url: plan.node.name().to_string(),
            value: extension_bytes.into(),
        };
        let mut inputs_rel = plan
            .node
            .inputs()
            .into_iter()
            .map(|plan| self.handle_plan(plan))
            .collect::<Result<Vec<_>>>()?;
        let rel_type = match inputs_rel.len() {
            0 => RelType::ExtensionLeaf(ExtensionLeafRel {
                common: None,
                detail: Some(detail),
            }),
            1 => RelType::ExtensionSingle(Box::new(ExtensionSingleRel {
                common: None,
                detail: Some(detail),
                input: Some(inputs_rel.pop().unwrap()),
            })),
            _ => RelType::ExtensionMulti(ExtensionMultiRel {
                common: None,
                detail: Some(detail),
                inputs: inputs_rel.into_iter().map(|r| *r).collect(),
            }),
        };
        Ok(Box::new(Rel {
            rel_type: Some(rel_type),
        }))
    }
}

/// Converts a complete DataFusion logical plan to Substrait, including logical
/// `MatchRecognize` nodes.
///
/// Ordinary nodes are delegated to DataFusion's Substrait producer. A matcher
/// node uses its retained source specification and the current relation
/// returned by [`export_input`].
///
/// # Errors
///
/// Returns an error when ordinary plan traversal or schema conversion fails,
/// a matcher node does not retain its `BoundMatchSource`, or the matcher
/// specification contains a feature or expression that cannot be encoded.
pub fn to_substrait_plan_with_match_recognize(
    plan: &LogicalPlan,
    state: &SessionState,
) -> Result<Box<Plan>> {
    let mut producer = MatchRecognizeSubstraitProducer::new(state);
    // Surrounding expressions may be encoded before the matcher is emitted.
    // Inspect the whole plan, including matchers reached from expressions.
    producer.preserve_substring_binding = plan.apply_with_subqueries(|node| {
        Ok(match node {
            LogicalPlan::Extension(extension)
                if extension.node.as_any().is::<MatchRecognize>() =>
            {
                TreeNodeRecursion::Stop
            }
            _ => TreeNodeRecursion::Continue,
        })
    })? == TreeNodeRecursion::Stop;
    let root = producer.handle_plan(plan)?;
    let names = to_substrait_named_struct(&mut producer, plan.schema())?.names;
    let expected_type_urls = if producer.emitted_match_recognize() {
        vec![MATCH_RECOGNIZE_TYPE_URL.to_string()]
    } else {
        vec![]
    };
    let extensions = producer.get_extensions();
    Ok(Box::new(Plan {
        version: Some(version::version_with_producer("datafusion")),
        extension_urns: vec![],
        extensions: extensions.into(),
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Root(RelRoot {
                input: Some(*root),
                names,
            })),
        }],
        advanced_extensions: None,
        expected_type_urls,
        parameter_bindings: vec![],
        type_aliases: vec![],
    }))
}

/// Encodes one logical `MatchRecognize` node as this package's Protobuf detail
/// message.
///
/// The node must retain the `BoundMatchSource` created by source planning.
/// The returned [`Any`] carries [`MATCH_RECOGNIZE_TYPE_URL`].
/// Export the relation returned by [`export_input`] alongside this detail;
/// field ordinals refer to that relation's schema.
///
/// Use [`MatchRecognizeSubstraitProducer`] for this package's window-modifier codec.
///
/// # Errors
///
/// Returns an error when the node has no retained bound source, its output
/// schema cannot be represented, or its source specification contains an
/// unsupported feature or expression.
pub fn encode_match_recognize_detail(
    producer: &mut impl SubstraitProducer,
    node: &MatchRecognize,
) -> Result<Any> {
    let export = export_input(node)?;
    encode_detail_with_schema(producer, node, export.schema())
}

fn encode_detail_with_schema(
    producer: &mut impl SubstraitProducer,
    node: &MatchRecognize,
    input_schema: &DFSchemaRef,
) -> Result<Any> {
    let payload = encode_payload(producer, node, input_schema)?;
    Ok(Any {
        type_url: MATCH_RECOGNIZE_TYPE_URL.to_string(),
        value: payload.encode_to_vec().into(),
    })
}

fn encode_payload(
    producer: &mut impl SubstraitProducer,
    node: &MatchRecognize,
    input_schema: &DFSchemaRef,
) -> Result<payload::MatchRecognizeRel> {
    let source = node.bound_source().ok_or_else(|| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE Substrait export requires the logical node's retained BoundMatchSource"
                .to_string(),
        )
    })?;
    let spec = source.canonical_spec().as_spec();
    let pattern = encode_pattern(&spec.pattern)?;
    let wire_capabilities = MatchRecognizePlanningCapabilities::required_for_spec(spec)?;
    let mut required_features = vec![
        MATCH_RECOGNIZE_EXTENSION_FEATURE.to_string(),
        DATAFUSION_WINDOW_MODIFIERS_FEATURE.to_string(),
        MATCH_RECOGNIZE_POSITIONAL_FIELD_REFS_FEATURE.to_string(),
    ];
    // The payload contains retained source, whose requirements survive pruning
    // even when the executable program no longer needs candidate state.
    if source.requirements().requires_match_aware_defines() {
        required_features.push(MATCH_RECOGNIZE_MATCH_AWARE_DEFINES_FEATURE.to_string());
    }
    if has_reluctant_quantifier(&spec.pattern) {
        required_features.push(MATCH_RECOGNIZE_RELUCTANT_QUANTIFIERS_FEATURE.to_string());
    }
    let (has_logical_offset, has_compound_navigation) = spec_navigation_features(spec)?;
    if has_logical_offset {
        required_features
            .push(MATCH_RECOGNIZE_LOGICAL_NAVIGATION_OFFSET_FEATURE.to_string());
    }
    if has_compound_navigation {
        required_features.push(MATCH_RECOGNIZE_COMPOUND_NAVIGATION_FEATURE.to_string());
    }
    if wire_capabilities.match_sequence_number() {
        required_features.push(DATAFUSION_MATCH_SEQUENCE_NUMBER_FEATURE.to_string());
    }
    if wire_capabilities.excluded() {
        required_features.push(DATAFUSION_EXCLUDED_FEATURE.to_string());
    }
    let semantic_node_finalizes_one_row =
        node.program().output().finalizes_selected_summaries();
    if semantic_node_finalizes_one_row {
        required_features.push(DATAFUSION_SEMANTIC_ONE_ROW_FEATURE.to_string());
    }

    let output_schema = to_substrait_named_struct(producer, node.schema())?;
    let partition_expressions = encode_exprs(producer, input_schema, &spec.partition_by)?;
    let sorts = spec
        .order_by
        .iter()
        .map(|sort| encode_relation_sort_expr(producer, input_schema, sort))
        .collect::<Result<Vec<_>>>()?;
    let definitions = spec
        .definitions
        .iter()
        .map(|definition| {
            Ok(payload::PatternDefinition {
                symbol: definition.symbol.clone(),
                predicate: Some(encode_source_expr(
                    producer,
                    input_schema,
                    &definition.predicate,
                )?),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let measures = spec
        .measures
        .iter()
        .map(|measure| {
            Ok(payload::RowPatternMeasure {
                name: measure.name.clone(),
                expression: Some(encode_source_expr(
                    producer,
                    input_schema,
                    &measure.expression,
                )?),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let retained_passthrough_input_fields = retained_source_fields(node, input_schema)?;
    let prepared_output_fields = prepared_output_fields(
        producer,
        node,
        input_schema,
        retained_passthrough_input_fields.len(),
    )?;
    let summary_output_fields =
        summary_output_fields(producer, node, input_schema, &spec.symbols)?;
    Ok(payload::MatchRecognizeRel {
        schema_version: Some(MATCH_RECOGNIZE_SCHEMA_VERSION),
        required_features,
        partition_expressions,
        sorts,
        rows_per_match: encode_rows_per_match(&spec.source_rows_per_match),
        after_match_skip: Some(encode_after_match_skip(&spec.after_match_skip)),
        pattern: Some(pattern),
        symbols: spec.symbols.clone(),
        definitions,
        measures,
        output_schema: Some(output_schema),
        output_contract: Some(payload::OutputContract {
            kind: Some(payload::output_contract::Kind::Derived(
                payload::DerivedOutput {},
            )),
        }),
        semantic_node: true,
        semantic_node_finalizes_one_row,
        retained_passthrough_input_fields,
        prepared_output_fields,
        summary_output_fields,
    })
}

fn input_field(schema: &DFSchema, column: &Column) -> Result<u32> {
    u32::try_from(schema.index_of_column(column)?).map_err(|_| {
        datafusion::common::DataFusionError::Plan(
            "MATCH_RECOGNIZE Substrait input ordinal exceeds uint32".into(),
        )
    })
}

fn retained_source_fields(node: &MatchRecognize, schema: &DFSchema) -> Result<Vec<u32>> {
    let mut retained = Vec::new();
    let mut generated = false;
    for &index in node.program().output().spec().passthrough_input_indices() {
        let (qualifier, field) = node.input().schema().qualified_field(index);
        let column = Column::new(qualifier.cloned(), field.name());
        if schema.qualified_field_from_column(&column).is_ok() {
            if generated {
                return plan_err!(
                    "MATCH_RECOGNIZE Substrait export cannot interleave source and prepared passthrough output"
                );
            }
            retained.push(input_field(schema, &column)?);
        } else {
            generated = true;
        }
    }
    Ok(retained)
}

fn prepared_output_fields(
    producer: &mut impl SubstraitProducer,
    node: &MatchRecognize,
    schema: &DFSchemaRef,
    retained_count: usize,
) -> Result<Vec<payload::PreparedOutputField>> {
    let mut fields = Vec::new();
    for (position, &index) in node
        .program()
        .output()
        .spec()
        .passthrough_input_indices()
        .iter()
        .enumerate()
        .skip(retained_count)
    {
        let (qualifier, field) = node.input().schema().qualified_field(index);
        if let Some(expression) = prepared_window_expr(node, index, schema)? {
            fields.push(payload::PreparedOutputField {
                output_field: u32::try_from(position).map_err(|_| {
                    datafusion::common::DataFusionError::Plan(
                        "MATCH_RECOGNIZE Substrait output ordinal exceeds uint32".into(),
                    )
                })?,
                expression: Some(producer.handle_expr(&expression, schema)?),
            });
        } else if !field.name().starts_with("__mr_") {
            let column = Column::new(qualifier.cloned(), field.name());
            return plan_err!(
                "MATCH_RECOGNIZE Substrait export cannot identify prepared output column '{column}'"
            );
        }
    }
    Ok(fields)
}

fn summary_output_fields(
    producer: &mut impl SubstraitProducer,
    node: &MatchRecognize,
    source_schema: &DFSchemaRef,
    symbols: &[String],
) -> Result<Vec<payload::SummaryOutputField>> {
    let output = node.program().output();
    let summaries = output.selected_match_summaries();
    if summaries.is_empty() {
        return Ok(Vec::new());
    }
    let spec = output.spec();
    let summary_start = spec.passthrough_input_indices().len()
        + spec.metadata_columns().len()
        + spec.classifier_bitset_symbols().len();
    let wire_schema = summary_wire_encode_schema(source_schema, symbols)?;
    let mut fields = Vec::with_capacity(summaries.len());
    for (offset, summary) in summaries.iter().enumerate() {
        let aggregate = summary.aggregate();
        let params = &aggregate.params;
        let args = params
            .args
            .iter()
            .map(|arg| {
                encode_summary_expr(
                    producer,
                    arg,
                    node,
                    source_schema,
                    &wire_schema,
                    symbols,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let filter = params
            .filter
            .as_deref()
            .map(|filter| {
                encode_summary_expr(
                    producer,
                    filter,
                    node,
                    source_schema,
                    &wire_schema,
                    symbols,
                )
            })
            .transpose()?;
        let order_by = params
            .order_by
            .iter()
            .map(|sort| {
                Ok(payload::SummarySortExpr {
                    expr: Some(encode_summary_expr(
                        producer,
                        &sort.expr,
                        node,
                        source_schema,
                        &wire_schema,
                        symbols,
                    )?),
                    direction: if sort.asc {
                        payload::SortDirection::Asc as i32
                    } else {
                        payload::SortDirection::Desc as i32
                    },
                    null_ordering: if sort.nulls_first {
                        payload::NullOrdering::First as i32
                    } else {
                        payload::NullOrdering::Last as i32
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        fields.push(payload::SummaryOutputField {
            output_field: u32::try_from(summary_start + offset).map_err(|_| {
                datafusion::common::DataFusionError::Plan(
                    "MATCH_RECOGNIZE Substrait output ordinal exceeds uint32".into(),
                )
            })?,
            function_name: aggregate.func.name().to_string(),
            args,
            distinct: params.distinct,
            filter,
            order_by,
            null_treatment: encode_null_treatment(&params.null_treatment),
        });
    }
    Ok(fields)
}

fn summary_wire_encode_schema(
    source_schema: &DFSchemaRef,
    symbols: &[String],
) -> Result<DFSchemaRef> {
    let metadata = MatchMetadataColumn::public_output();
    let classifiers = classifier_bits_arrow_fields(symbols);
    let mut fields = Vec::with_capacity(
        source_schema.fields().len() + metadata.len() + classifiers.len(),
    );
    for field in source_schema.fields() {
        let index = fields.len();
        let mut field = field.as_ref().clone();
        field.set_nullable(true);
        fields.push((
            None,
            Arc::new(field.with_name(format!("__mr_wire_{index}"))),
        ));
    }
    for column in metadata {
        let index = fields.len();
        let field = column.arrow_field();
        fields.push((
            None,
            Arc::new(
                field
                    .as_ref()
                    .clone()
                    .with_name(format!("__mr_wire_{index}")),
            ),
        ));
    }
    for field in classifiers {
        let index = fields.len();
        fields.push((
            None,
            Arc::new(
                field
                    .as_ref()
                    .clone()
                    .with_name(format!("__mr_wire_{index}")),
            ),
        ));
    }
    Ok(Arc::new(DFSchema::new_with_metadata(
        fields,
        HashMap::new(),
    )?))
}

fn encode_summary_expr(
    producer: &mut impl SubstraitProducer,
    expression: &Expr,
    node: &MatchRecognize,
    source_schema: &DFSchema,
    wire_schema: &DFSchemaRef,
    symbols: &[String],
) -> Result<proto::Expression> {
    let rewritten =
        rewrite_summary_expr_for_wire(expression, node, source_schema, symbols)?;
    producer.handle_expr(&rewritten, wire_schema)
}

fn rewrite_summary_expr_for_wire(
    expression: &Expr,
    node: &MatchRecognize,
    source_schema: &DFSchema,
    symbols: &[String],
) -> Result<Expr> {
    let metadata = MatchMetadataColumn::public_output();
    let source_len = source_schema.fields().len();
    let classifier_start = source_len + metadata.len();
    let expanded = expand_prepared_source_exprs(expression.clone(), node, source_schema)?;
    Ok(expanded
        .transform_up(|expr| {
            let Expr::Column(column) = &expr else {
                return Ok(Transformed::no(expr));
            };
            let index = if column.relation.is_none()
                && let Some(offset) = metadata
                    .iter()
                    .position(|meta| meta.as_ref() == column.name.as_str())
            {
                source_len + offset
            } else if column.relation.is_none()
                && let Some(offset) = symbols
                    .iter()
                    .position(|symbol| classifier_bits_col_name(symbol) == column.name)
            {
                classifier_start + offset
            } else {
                source_schema.index_of_column(column)?
            };
            Ok(Transformed::yes(Expr::Column(Column::from_name(format!(
                "__mr_wire_{index}"
            )))))
        })?
        .data)
}

// Express computed preparation keys in their source columns rather than private
// helpers so wire identities cross the source boundary cleanly.
pub(super) fn expand_prepared_source_exprs(
    expression: Expr,
    node: &MatchRecognize,
    source_schema: &DFSchema,
) -> Result<Expr> {
    Ok(expression
        .transform_down(|expression| {
            if let Expr::Column(column) = &expression
                && column.relation.is_none()
                && source_schema.index_of_column(column).is_err()
                && let Some(prepared) = node.prepared_source_expr(&column.name)
                && !matches!(prepared, Expr::WindowFunction(_))
            {
                return Ok(Transformed::yes(prepared.clone()));
            }
            Ok(Transformed::no(expression))
        })?
        .data)
}

// Follow identity projections to the window that created this value. Its
// expression, rather than a display name containing source aliases, identifies
// the corresponding value after import.
pub(super) fn prepared_window_expr(
    node: &MatchRecognize,
    index: usize,
    source_schema: &DFSchema,
) -> Result<Option<Expr>> {
    current_prepared_window_expr(node.input(), index)?
        .map(|expression| expand_prepared_source_exprs(expression, node, source_schema))
        .transpose()
}

fn current_prepared_window_expr(
    input: &LogicalPlan,
    index: usize,
) -> Result<Option<Expr>> {
    match input {
        LogicalPlan::Projection(projection) => {
            match projection.expr[index].clone().unalias() {
                Expr::Column(column) => current_prepared_window_expr(
                    &projection.input,
                    projection.input.schema().index_of_column(&column)?,
                ),
                _ => Ok(None),
            }
        }
        LogicalPlan::Window(window) => {
            let source_fields = window.input.schema().fields().len();
            if index < source_fields {
                current_prepared_window_expr(&window.input, index)
            } else {
                Ok(Some(
                    window.window_expr[index - source_fields].clone().unalias(),
                ))
            }
        }
        _ => Ok(None),
    }
}

pub(super) fn encode_exprs(
    producer: &mut impl SubstraitProducer,
    input_schema: &DFSchemaRef,
    exprs: &[BoundMatchExpr],
) -> Result<Vec<payload::SourceExpression>> {
    exprs
        .iter()
        .map(|expr| encode_source_expr(producer, input_schema, expr))
        .collect()
}

pub(super) fn encode_source_expr(
    producer: &mut impl SubstraitProducer,
    input_schema: &DFSchemaRef,
    expr: &BoundMatchExpr,
) -> Result<payload::SourceExpression> {
    use payload::source_expression::Kind;

    enum Step<'a> {
        Visit(&'a BoundMatchExpr),
        Build(&'a BoundMatchExpr, usize),
    }

    // Match import's iterative traversal: accepted source depths must also
    // export on ordinary worker stacks. Importer-native leaves stay opaque.
    let mut pending = vec![Step::Visit(expr)];
    let mut values = Vec::new();
    while let Some(step) = pending.pop() {
        match step {
            Step::Build(expr, start) => {
                let value = rebuild_source_expr(producer, expr, values.drain(start..))?;
                values.push(value);
            }
            Step::Visit(expr) => {
                let kind = match expr {
                    BoundMatchExpr::InputExpr(expr) => {
                        Kind::InputExpression(producer.handle_expr(expr, input_schema)?)
                    }
                    BoundMatchExpr::InputColumn(column) => {
                        Kind::InputField(input_field(input_schema, column)?)
                    }
                    BoundMatchExpr::PatternField(field) => {
                        Kind::PatternField(payload::PatternFieldRef {
                            symbol: field.symbol.clone(),
                            input_field: Some(input_field(input_schema, &field.column)?),
                        })
                    }
                    BoundMatchExpr::Metadata(metadata) => {
                        Kind::Metadata(encode_metadata(metadata))
                    }
                    BoundMatchExpr::Literal(value) => {
                        Kind::InputExpression(producer.handle_expr(
                            &Expr::Literal(value.clone(), None),
                            input_schema,
                        )?)
                    }
                    BoundMatchExpr::Like { .. } => {
                        return plan_err!(
                            "MATCH_RECOGNIZE Substrait export does not support LIKE source expressions"
                        );
                    }
                    expr => {
                        pending.push(Step::Build(expr, values.len()));
                        let first_child = pending.len();
                        expr.try_for_each_child(|child| {
                            pending.push(Step::Visit(child));
                            Ok(())
                        })?;
                        // The work stack visits the leftmost child first.
                        pending[first_child..].reverse();
                        continue;
                    }
                };
                values.push(payload::SourceExpression { kind: Some(kind) });
            }
        }
    }
    Ok(values.pop().expect("one encoded source expression"))
}

fn rebuild_source_expr(
    producer: &mut impl SubstraitProducer,
    expr: &BoundMatchExpr,
    mut children: impl Iterator<Item = payload::SourceExpression>,
) -> Result<payload::SourceExpression> {
    use payload::source_expression::Kind;

    let mut next = || children.next().expect("encoded source child");
    let kind = match expr {
        BoundMatchExpr::Navigation(navigation) => {
            Kind::Navigation(encode_navigation(navigation, children))
        }
        BoundMatchExpr::Aggregate(aggregate) => {
            Kind::Aggregate(encode_aggregate(aggregate, children))
        }
        BoundMatchExpr::Alias { name, .. } => Kind::Alias(payload::AliasExpr {
            expr: Some(Box::new(next())),
            name: name.clone(),
        }),
        BoundMatchExpr::ScalarFunction { name, .. } => {
            Kind::ScalarFunction(payload::ScalarFunctionCall {
                name: name.clone(),
                args: children.collect(),
            })
        }
        BoundMatchExpr::Unary { op, .. } => Kind::Unary(payload::UnaryExpr {
            op: encode_unary_operator(*op).to_string(),
            expr: Some(Box::new(next())),
        }),
        BoundMatchExpr::Binary { op, .. } => Kind::Binary(payload::BinaryExpr {
            left: Some(Box::new(next())),
            op: encode_binary_operator(op)?,
            right: Some(Box::new(next())),
        }),
        BoundMatchExpr::Case {
            expr,
            when_then,
            else_expr,
        } => Kind::Case(payload::CaseExpr {
            expr: expr.as_ref().map(|_| Box::new(next())),
            when_then: when_then
                .iter()
                .map(|_| payload::WhenThen {
                    when: Some(next()),
                    then: Some(next()),
                })
                .collect(),
            else_expr: else_expr.as_ref().map(|_| Box::new(next())),
        }),
        BoundMatchExpr::Predicate { kind, .. } => {
            Kind::Predicate(payload::PredicateExpr {
                kind: encode_predicate_kind(kind),
                expr: Some(Box::new(next())),
            })
        }
        BoundMatchExpr::Between { negated, .. } => Kind::Between(payload::BetweenExpr {
            expr: Some(Box::new(next())),
            negated: *negated,
            low: Some(Box::new(next())),
            high: Some(Box::new(next())),
        }),
        BoundMatchExpr::InList { negated, .. } => Kind::InList(payload::InListExpr {
            expr: Some(Box::new(next())),
            list: children.collect(),
            negated: *negated,
        }),
        BoundMatchExpr::Cast { data_type, .. } => Kind::Cast(payload::CastExpr {
            expr: Some(Box::new(next())),
            data_type: Some(to_substrait_cast_type(producer, data_type)?),
        }),
        BoundMatchExpr::InputExpr(_)
        | BoundMatchExpr::InputColumn(_)
        | BoundMatchExpr::PatternField(_)
        | BoundMatchExpr::Metadata(_)
        | BoundMatchExpr::Literal(_)
        | BoundMatchExpr::Like { .. } => {
            unreachable!("source leaves do not need rebuilding")
        }
    };
    Ok(payload::SourceExpression { kind: Some(kind) })
}

fn encode_navigation(
    navigation: &BoundMatchNavigation,
    mut children: impl Iterator<Item = payload::SourceExpression>,
) -> payload::NavigationFunction {
    let (kind, offset, default) = match navigation {
        MatchNavigation::First { offset, .. } => {
            (payload::NavigationKind::First, offset.is_some(), false)
        }
        MatchNavigation::Last { offset, .. } => {
            (payload::NavigationKind::Last, offset.is_some(), false)
        }
        MatchNavigation::Prev {
            offset, default, ..
        } => (
            payload::NavigationKind::Prev,
            offset.is_some(),
            default.is_some(),
        ),
        MatchNavigation::Next {
            offset, default, ..
        } => (
            payload::NavigationKind::Next,
            offset.is_some(),
            default.is_some(),
        ),
    };
    let mut next = || Box::new(children.next().expect("encoded navigation child"));
    payload::NavigationFunction {
        kind: kind as i32,
        expr: Some(next()),
        offset: offset.then(&mut next),
        default: default.then(&mut next),
    }
}

fn encode_aggregate(
    aggregate: &BoundMatchAggregateCall,
    mut children: impl Iterator<Item = payload::SourceExpression>,
) -> payload::AggregateCall {
    let mut next = || children.next().expect("encoded aggregate child");
    payload::AggregateCall {
        name: aggregate.name.clone(),
        args: (0..aggregate.args.len()).map(|_| next()).collect(),
        distinct: aggregate.distinct,
        filter: aggregate.filter.as_ref().map(|_| Box::new(next())),
        order_by: aggregate
            .order_by
            .iter()
            .map(|sort| encode_aggregate_sort_expr(sort, next()))
            .collect(),
        null_treatment: encode_null_treatment(&aggregate.null_treatment),
        wildcard_symbol: aggregate.wildcard_symbol.clone(),
    }
}

pub(super) fn encode_relation_sort_expr(
    producer: &mut impl SubstraitProducer,
    input_schema: &DFSchemaRef,
    sort: &MatchRecognizeSortExpr<BoundMatchExpr>,
) -> Result<payload::SourceSortExpr> {
    Ok(payload::SourceSortExpr {
        expr: Some(encode_source_expr(producer, input_schema, &sort.expr)?),
        direction: match sort.direction {
            MatchRecognizeSortDirection::Asc => payload::SortDirection::Asc as i32,
            MatchRecognizeSortDirection::Desc => payload::SortDirection::Desc as i32,
        },
        null_ordering: match sort.null_ordering {
            MatchRecognizeNullOrdering::First => payload::NullOrdering::First as i32,
            MatchRecognizeNullOrdering::Last => payload::NullOrdering::Last as i32,
        },
    })
}

fn encode_aggregate_sort_expr(
    sort: &BoundMatchExprSort,
    expr: payload::SourceExpression,
) -> payload::SourceSortExpr {
    payload::SourceSortExpr {
        expr: Some(expr),
        direction: if sort.asc {
            payload::SortDirection::Asc as i32
        } else {
            payload::SortDirection::Desc as i32
        },
        null_ordering: if sort.nulls_first {
            payload::NullOrdering::First as i32
        } else {
            payload::NullOrdering::Last as i32
        },
    }
}

pub(super) fn encode_metadata(metadata: &MatchMetadataFunction) -> i32 {
    match metadata {
        MatchMetadataFunction::Classifier => payload::MetadataFunction::Classifier as i32,
        MatchMetadataFunction::MatchNumber => {
            payload::MetadataFunction::MatchNumber as i32
        }
        MatchMetadataFunction::MatchSequenceNumber => {
            payload::MetadataFunction::MatchSequenceNumber as i32
        }
        MatchMetadataFunction::Excluded => payload::MetadataFunction::Excluded as i32,
    }
}

pub(super) fn encode_null_treatment(null_treatment: &Option<expr::NullTreatment>) -> i32 {
    match null_treatment {
        None => payload::NullTreatment::Unspecified as i32,
        Some(expr::NullTreatment::RespectNulls) => {
            payload::NullTreatment::RespectNulls as i32
        }
        Some(expr::NullTreatment::IgnoreNulls) => {
            payload::NullTreatment::IgnoreNulls as i32
        }
    }
}

pub(super) fn encode_unary_operator(op: MatchUnaryOperator) -> &'static str {
    match op {
        MatchUnaryOperator::Not => "not",
        MatchUnaryOperator::Minus => "-",
        MatchUnaryOperator::Plus => "+",
    }
}

pub(super) fn encode_binary_operator(op: &Operator) -> Result<i32> {
    let op = match op {
        Operator::Eq => payload::BinaryOperator::Eq,
        Operator::NotEq => payload::BinaryOperator::NotEq,
        Operator::Lt => payload::BinaryOperator::Lt,
        Operator::LtEq => payload::BinaryOperator::LtEq,
        Operator::Gt => payload::BinaryOperator::Gt,
        Operator::GtEq => payload::BinaryOperator::GtEq,
        Operator::Plus => payload::BinaryOperator::Plus,
        Operator::Minus => payload::BinaryOperator::Minus,
        Operator::Multiply => payload::BinaryOperator::Multiply,
        Operator::Divide => payload::BinaryOperator::Divide,
        Operator::Modulo => payload::BinaryOperator::Modulo,
        Operator::And => payload::BinaryOperator::And,
        Operator::Or => payload::BinaryOperator::Or,
        _ => {
            return plan_err!(
                "MATCH_RECOGNIZE Substrait export does not support binary operator {:?}",
                op
            );
        }
    };
    Ok(op as i32)
}

pub(super) fn encode_predicate_kind(kind: &MatchPredicateKind) -> i32 {
    match kind {
        MatchPredicateKind::IsNull => payload::PredicateKind::IsNull as i32,
        MatchPredicateKind::IsNotNull => payload::PredicateKind::IsNotNull as i32,
        MatchPredicateKind::IsTrue => payload::PredicateKind::IsTrue as i32,
        MatchPredicateKind::IsFalse => payload::PredicateKind::IsFalse as i32,
        MatchPredicateKind::IsUnknown => payload::PredicateKind::IsUnknown as i32,
        MatchPredicateKind::IsNotTrue => payload::PredicateKind::IsNotTrue as i32,
        MatchPredicateKind::IsNotFalse => payload::PredicateKind::IsNotFalse as i32,
        MatchPredicateKind::IsNotUnknown => payload::PredicateKind::IsNotUnknown as i32,
    }
}

pub(super) fn encode_rows_per_match(rows_per_match: &RowsPerMatch) -> i32 {
    match rows_per_match {
        RowsPerMatch::OneRow => payload::RowsPerMatch::OneRow as i32,
        RowsPerMatch::AllRows(EmptyMatchesMode::Show) => {
            payload::RowsPerMatch::AllRowsShowEmpty as i32
        }
        RowsPerMatch::AllRows(EmptyMatchesMode::Omit) => {
            payload::RowsPerMatch::AllRowsOmitEmpty as i32
        }
        RowsPerMatch::AllRows(EmptyMatchesMode::WithUnmatched) => {
            payload::RowsPerMatch::AllRowsWithUnmatched as i32
        }
    }
}

pub(super) fn encode_after_match_skip(skip: &AfterMatchSkip) -> payload::AfterMatchSkip {
    use payload::AfterMatchSkipKind;

    let (kind, symbol) = match skip {
        AfterMatchSkip::PastLastRow => (AfterMatchSkipKind::PastLastRow, None),
        AfterMatchSkip::ToNextRow => (AfterMatchSkipKind::ToNextRow, None),
        AfterMatchSkip::ToFirst(symbol) => (AfterMatchSkipKind::ToFirst, Some(symbol)),
        AfterMatchSkip::ToLast(symbol) => (AfterMatchSkipKind::ToLast, Some(symbol)),
    };
    payload::AfterMatchSkip {
        kind: kind as i32,
        symbol: symbol.cloned().unwrap_or_default(),
    }
}

pub(super) fn encode_pattern(pattern: &Pattern) -> Result<payload::RowPattern> {
    // MatchRecognizeRel.pattern enters the first nested message.
    encode_pattern_at_depth(pattern, 1)
}

fn encode_pattern_at_depth(
    pattern: &Pattern,
    depth: usize,
) -> Result<payload::RowPattern> {
    use payload::row_pattern::Kind;

    // Every oneof variant except the scalar anchors enters another message.
    let scalar_anchor = matches!(pattern, Pattern::Symbol(Symbol::Start | Symbol::End));
    if depth + usize::from(!scalar_anchor) > wire::PROST_RECURSION_LIMIT {
        return plan_err!(
            "MATCH_RECOGNIZE row pattern exceeds Prost's wire nesting limit of {}",
            wire::PROST_RECURSION_LIMIT
        );
    }
    let kind = match pattern {
        Pattern::Symbol(Symbol::Start) => {
            Kind::Symbol(payload::PatternSymbol::Start as i32)
        }
        Pattern::Symbol(Symbol::End) => Kind::Symbol(payload::PatternSymbol::End as i32),
        Pattern::Symbol(Symbol::Named(name)) => {
            Kind::NamedSymbol(payload::NamedSymbol { name: name.clone() })
        }
        Pattern::Exclude(Symbol::Named(name)) => {
            Kind::Exclude(payload::NamedSymbol { name: name.clone() })
        }
        Pattern::Exclude(symbol) => {
            return plan_err!(
                "MATCH_RECOGNIZE Substrait export supports only named-symbol exclusion, got {:?}",
                symbol
            );
        }
        Pattern::Permute(symbols) => {
            let mut names = Vec::with_capacity(symbols.len());
            for symbol in symbols {
                match symbol {
                    Symbol::Named(name) => names.push(name.clone()),
                    Symbol::Start | Symbol::End => {
                        return plan_err!(
                            "MATCH_RECOGNIZE Substrait export supports only named-symbol PERMUTE entries"
                        );
                    }
                }
            }
            Kind::Permute(payload::SymbolList { names })
        }
        Pattern::Concat(patterns) | Pattern::Alternation(patterns) => {
            let kind = if matches!(pattern, Pattern::Concat(_)) {
                payload::PatternListKind::Concat
            } else {
                payload::PatternListKind::Alternation
            };
            Kind::List(payload::PatternList {
                kind: kind as i32,
                patterns: patterns
                    .iter()
                    .map(|child| encode_pattern_at_depth(child, depth + 2))
                    .collect::<Result<Vec<_>>>()?,
            })
        }
        Pattern::Group(pattern) => {
            Kind::Group(Box::new(encode_pattern_at_depth(pattern, depth + 1)?))
        }
        Pattern::Repetition(pattern, quantifier) => {
            let (quantifier, lower, upper) = quantifier::encode(quantifier);
            Kind::Repetition(payload::PatternRepetition {
                pattern: Some(Box::new(encode_pattern_at_depth(pattern, depth + 2)?)),
                quantifier,
                lower,
                upper,
            })
        }
    };
    Ok(payload::RowPattern { kind: Some(kind) })
}
