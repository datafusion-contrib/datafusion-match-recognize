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

//! Give computed partition keys one input value shared by matching and output.

use std::sync::LazyLock;

use crate::compat::float_semantics::{
    has_float_leaf, normalize_floats, normalize_scalar,
};
use crate::planning::NamedExpr;
use crate::planning::logical::LoweredMatchSpec;
use crate::planning::logical::utils::ExprBindings;
use datafusion::arrow::datatypes::{DataType, FieldRef};
#[cfg(any(test, feature = "substrait"))]
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{TransformedResult, TreeNode};
use datafusion::common::{DFSchema, Result, internal_datafusion_err};
use datafusion::logical_expr::{
    ColumnarValue, Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, SortExpr, Volatility, lit,
};
use datafusion::optimizer::analyzer::type_coercion::TypeCoercionRewriter;

static VOLATILE_KEY: LazyLock<ScalarUDF> =
    LazyLock::new(|| ScalarUDF::new_from_impl(VolatileKey));
static VOLATILE_KEY_SIGNATURE: LazyLock<Signature> =
    LazyLock::new(|| Signature::any(2, Volatility::Volatile));

/// Keeps distinct source occurrences apart in DataFusion's projection properties.
#[derive(Debug, PartialEq, Eq, Hash)]
struct VolatileKey;

impl ScalarUDFImpl for VolatileKey {
    fn name(&self) -> &str {
        "__mr_volatile_key"
    }

    fn signature(&self) -> &Signature {
        &VOLATILE_KEY_SIGNATURE
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        arg_types.first().cloned().ok_or_else(missing_volatile_key)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        args.arg_fields
            .first()
            .cloned()
            .ok_or_else(missing_volatile_key)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        args.args
            .into_iter()
            .next()
            .ok_or_else(missing_volatile_key)
    }
}

fn missing_volatile_key() -> datafusion::common::DataFusionError {
    internal_datafusion_err!("MATCH_RECOGNIZE volatile key marker is missing its value")
}

/// Partition equality follows DataFusion GROUP BY, while ORDER BY and the
/// values seen by DEFINE and MEASURES use the original input bits.
#[derive(Debug, PartialEq, Eq, Hash)]
struct PartitionFloatKey;

static PARTITION_FLOAT_KEY: LazyLock<ScalarUDF> =
    LazyLock::new(|| ScalarUDF::new_from_impl(PartitionFloatKey));
static PARTITION_FLOAT_SIGNATURE: LazyLock<Signature> =
    LazyLock::new(|| Signature::any(1, Volatility::Immutable));

impl ScalarUDFImpl for PartitionFloatKey {
    fn name(&self) -> &str {
        "__mr_partition_float_key"
    }

    fn signature(&self) -> &Signature {
        &PARTITION_FLOAT_SIGNATURE
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        Ok(arg_types[0].clone())
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(args.arg_fields[0].clone())
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        match args.args.into_iter().next() {
            Some(ColumnarValue::Array(array)) => {
                Ok(ColumnarValue::Array(normalize_floats(&array)))
            }
            Some(ColumnarValue::Scalar(value)) => {
                Ok(ColumnarValue::Scalar(normalize_scalar(value)))
            }
            None => {
                datafusion::common::internal_err!("missing MATCH_RECOGNIZE partition key")
            }
        }
    }
}

pub(crate) fn normalize_partition_keys(
    keys: &mut [Expr],
    schema: &DFSchema,
) -> Result<()> {
    for key in keys {
        // Probe without retaining casts: the session-aware analyzer still owns
        // coercion of the actual key, including timestamp expressions.
        let data_type = key
            .clone()
            .rewrite(&mut TypeCoercionRewriter::new(schema))
            .data()
            .and_then(|coerced| coerced.get_type(schema))
            .or_else(|_| key.get_type(schema))?;
        if has_float_leaf(&data_type) {
            *key = PARTITION_FLOAT_KEY.call(vec![key.clone()]);
        }
    }
    Ok(())
}

/// Recover an original source expression from the retained preparation.
#[cfg(any(test, feature = "substrait"))]
pub(crate) fn prepared_key_source(expr: &Expr) -> Option<&Expr> {
    let Expr::ScalarFunction(call) = expr else {
        return None;
    };
    match call.args.as_slice() {
        [value, Expr::Literal(ScalarValue::UInt64(Some(_)), _)]
            if call.func.inner().is::<VolatileKey>() =>
        {
            // A volatile floating key is normalized inside its occurrence tag.
            Some(prepared_key_source(value).unwrap_or(value))
        }
        [value] if call.func.inner().is::<PartitionFloatKey>() => Some(value),
        _ => None,
    }
}

/// Bind each volatile key independently before lowering navigation that reuses it.
pub(crate) fn materialize_volatile_keys<'a>(
    input: &LogicalPlan,
    partition_by: &mut [Expr],
    order_by: &mut [SortExpr],
    reserved: impl IntoIterator<Item = &'a str>,
) -> Result<(LogicalPlan, Vec<NamedExpr>)> {
    let mut volatile_keys = partition_by
        .iter_mut()
        .chain(order_by.iter_mut().map(|sort| &mut sort.expr))
        .filter(|key| key.is_volatile())
        .peekable();
    if volatile_keys.peek().is_none() {
        return Ok((input.clone(), Vec::new()));
    }

    let mut bindings = ExprBindings::new(input.schema(), reserved);
    for (key, occurrence) in volatile_keys.zip(0_u64..) {
        // DataFusion's projection properties group equal expressions even
        // when they can evaluate differently. The occurrence survives child
        // expression simplification and projection merging.
        let tagged = VOLATILE_KEY.call(vec![key.clone(), lit(occurrence)]);
        *key = Expr::Column(bindings.register(tagged));
    }
    let prepared = bindings.into_named_exprs();
    let input = project_keys(input.clone(), &prepared)?;
    Ok((input, prepared))
}

pub(crate) fn materialize_partition_keys(
    input: LogicalPlan,
    spec: &mut LoweredMatchSpec,
) -> Result<(LogicalPlan, Vec<NamedExpr>)> {
    let mut bindings = ExprBindings::new(
        input.schema(),
        spec.measures
            .iter()
            .filter_map(|measure| measure.name.as_deref()),
    );
    let mut has_computed_key = false;
    for expression in &spec.partition_by {
        // Volatile key occurrences already have individual input columns.
        // Direct columns and literals also have stable input identities.
        if matches!(expression, Expr::Column(_) | Expr::Literal(..))
            || expression.is_volatile()
        {
            continue;
        }
        bindings.register(expression.clone());
        has_computed_key = true;
    }
    if !has_computed_key {
        return Ok((input, Vec::new()));
    }

    for expression in &mut spec.partition_by {
        *expression = bindings.rebase(expression)?;
    }
    for sort in &mut spec.order_by {
        sort.expr = bindings.rebase(&sort.expr)?;
    }
    for definition in &mut spec.definitions {
        definition.predicate = bindings.rebase(&definition.predicate)?;
    }
    for measure in &mut spec.measures {
        measure.expression = bindings.rebase(&measure.expression)?;
    }
    let prepared = bindings.into_named_exprs();
    let input = project_keys(input, &prepared)?;
    Ok((input, prepared))
}

fn project_keys(input: LogicalPlan, prepared: &[NamedExpr]) -> Result<LogicalPlan> {
    if prepared.is_empty() {
        return Ok(input);
    }
    // Keep source fields first for source export. The projected key expressions
    // retain their original column bindings.
    let projection = input
        .schema()
        .columns()
        .into_iter()
        .map(Expr::Column)
        .chain(prepared.iter().map(|key| key.expr.clone().alias(&key.name)))
        .collect::<Vec<_>>();
    LogicalPlanBuilder::from(input).project(projection)?.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        AfterMatchSkip, EmptyMatchesMode, MatchRecognizeDefinition,
        MatchRecognizeMeasure, MatchRecognizeNullOrdering, MatchRecognizeOutputContract,
        MatchRecognizeSortDirection, MatchRecognizeSortExpr, Pattern, RowsPerMatch,
        Symbol,
    };
    use datafusion::arrow::datatypes::DataType;
    use datafusion::logical_expr::{col, create_udf};
    use std::sync::Arc;

    // Disabled on branch-55 (DataFusion 55.3): DataFusion 55.3 Expr::Case::get_type returns the first branch type instead of the coerced numeric supertype (fixed in DataFusion 56).
    /*
    #[test]
    fn mixed_numeric_partition_key_is_normalized_after_coercion() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i32), lit(-0.0_f64)]])?
            .project(vec![col("column1").alias("i"), col("column2").alias("f")])?
            .build()?;
        // Mixed Int32/Float64 CASE coerces to Float64 and must be wrapped in
        // PARTITION_FLOAT_KEY so -0.0/0.0 and NaN normalize consistently.
        let key =
            datafusion::logical_expr::when(lit(true), col("i")).otherwise(col("f"))?;
        assert_eq!(key.get_type(input.schema())?, DataType::Float64);
        let mut keys = [key.clone()];
        normalize_partition_keys(&mut keys, input.schema())?;
        assert_eq!(keys[0], PARTITION_FLOAT_KEY.call(vec![key.clone()]));
        assert_eq!(prepared_key_source(&keys[0]), Some(&key));
        let coerced = keys[0]
            .clone()
            .rewrite(&mut TypeCoercionRewriter::new(input.schema()))
            .data()?;
        assert_eq!(coerced.get_type(input.schema())?, DataType::Float64);
        // Materialization projects the already-normalized key, so it needs no
        // second type probe and retains the marker through analyzer coercion.
        let projected = project_keys(
            input,
            &[NamedExpr {
                expr: keys[0].clone(),
                name: "key".into(),
            }],
        )?;
        let LogicalPlan::Projection(projection) = projected else {
            unreachable!()
        };
        assert_eq!(projection.expr.last(), Some(&keys[0].clone().alias("key")));
        Ok(())
    }
    */

    #[test]
    fn coalesce_partition_key_probes_coerced_type_and_retains_normalization() -> Result<()>
    {
        use datafusion::common::config::ConfigOptions;
        use datafusion::optimizer::analyzer::{
            AnalyzerRule, type_coercion::TypeCoercion,
        };

        let input = LogicalPlanBuilder::values(vec![vec![lit(1_i32), lit(-0.0_f64)]])?
            .project(vec![col("column1").alias("i"), col("column2").alias("f")])?
            .build()?;
        let key = datafusion::functions::core::coalesce().call(vec![col("i"), col("f")]);
        // DataFusion 56 resolves COALESCE's coerced Float64 return type even
        // before the analyzer inserts the argument cast.
        assert_eq!(key.get_type(input.schema())?, DataType::Float64);
        let mut keys = [key.clone()];
        normalize_partition_keys(&mut keys, input.schema())?;
        assert_eq!(keys[0], PARTITION_FLOAT_KEY.call(vec![key.clone()]));
        let coerced = keys[0]
            .clone()
            .rewrite(&mut TypeCoercionRewriter::new(input.schema()))
            .data()?;
        assert!(prepared_key_source(&coerced).is_some());
        assert_eq!(coerced.get_type(input.schema())?, DataType::Float64);
        let projected = project_keys(
            input,
            &[NamedExpr {
                expr: keys[0].clone(),
                name: "key".into(),
            }],
        )?;
        let analyzed =
            TypeCoercion::new().analyze(projected, &ConfigOptions::default())?;
        let LogicalPlan::Projection(projection) = analyzed else {
            unreachable!()
        };
        let Some(Expr::Alias(alias)) = projection.expr.last() else {
            unreachable!()
        };
        let inner =
            prepared_key_source(&alias.expr).expect("partition normalization retained");
        assert_eq!(*alias.expr, PARTITION_FLOAT_KEY.call(vec![inner.clone()]));
        assert_ne!(inner, &key, "analyzer must coerce the inner COALESCE");
        assert_eq!(
            inner.get_type(projection.input.schema())?,
            DataType::Float64
        );
        Ok(())
    }

    #[test]
    fn identical_volatile_input_keys_get_distinct_projection_expressions() -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(3_i64)]])?.build()?;
        let volatile = datafusion::functions::math::random().call(vec![]);
        let mut partition = vec![volatile.clone()];
        let mut order = vec![SortExpr::new(volatile.clone(), false, true)];

        let (projected, prepared) = materialize_volatile_keys(
            &input,
            &mut partition,
            &mut order,
            ["__mr_expr_0"],
        )?;
        assert_eq!(prepared.len(), 2);
        assert_ne!(prepared[0].expr, prepared[1].expr);
        assert!(
            prepared
                .iter()
                .all(|key| prepared_key_source(&key.expr) == Some(&volatile))
        );
        assert_eq!(partition, [col("__mr_expr_0_")]);
        assert_eq!(order, [SortExpr::new(col("__mr_expr_1"), false, true)]);
        assert_eq!(projected.schema().columns()[0], input.schema().columns()[0]);
        assert_eq!(projected.schema().fields().len(), 3);
        Ok(())
    }

    #[test]
    fn duplicate_computed_keys_share_a_column_without_sharing_volatile_calls()
    -> Result<()> {
        let input = LogicalPlanBuilder::values(vec![vec![lit(3_i64)]])?
            .project(vec![col("column1").alias("value")])?
            .alias("events")?
            .build()?;
        let source_column = input.schema().columns()[0].clone();
        let source = Expr::Column(source_column.clone());
        let key = source.clone() % lit(2_i64);
        let volatile = create_udf(
            "volatile_key",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Volatile,
            Arc::new(|args| Ok(args[0].clone())),
        )
        .call(vec![source.clone()])
            + lit(1_i64);
        let mut spec = LoweredMatchSpec {
            partition_by: vec![
                key.clone(),
                key.clone(),
                volatile.clone(),
                source.clone(),
                lit(7_i64),
            ],
            order_by: vec![
                MatchRecognizeSortExpr {
                    expr: key.clone(),
                    direction: MatchRecognizeSortDirection::Desc,
                    null_ordering: MatchRecognizeNullOrdering::Last,
                },
                MatchRecognizeSortExpr {
                    expr: volatile.clone(),
                    direction: MatchRecognizeSortDirection::Asc,
                    null_ordering: MatchRecognizeNullOrdering::First,
                },
            ],
            source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            after_match_skip: AfterMatchSkip::PastLastRow,
            pattern: Pattern::Symbol(Symbol::Named("A".into())),
            symbols: vec!["A".into()],
            definitions: vec![MatchRecognizeDefinition {
                symbol: "A".into(),
                predicate: key.clone().eq(volatile.clone()),
            }],
            measures: vec![MatchRecognizeMeasure {
                name: Some("mixed".into()),
                expression: key.clone() + volatile.clone(),
            }],
            output: MatchRecognizeOutputContract::Derived,
        };

        let (prepared, bindings) = materialize_partition_keys(input, &mut spec)?;
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].expr, key);
        let column = col(&bindings[0].name);
        assert_eq!(
            spec.partition_by,
            [
                column.clone(),
                column.clone(),
                volatile.clone(),
                source,
                lit(7_i64),
            ]
        );
        assert_eq!(spec.order_by[0].expr, column);
        assert_eq!(spec.order_by[1].expr, volatile);
        assert_eq!(
            spec.definitions[0].predicate,
            column.clone().eq(volatile.clone())
        );
        assert_eq!(spec.measures[0].expression, column + volatile);
        assert_eq!(
            spec.order_by[0].direction,
            MatchRecognizeSortDirection::Desc
        );
        assert_eq!(prepared.schema().columns()[0], source_column);
        assert_eq!(prepared.schema().fields().len(), 2);
        Ok(())
    }
}
