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
use crate::compat::Metadata;
use crate::core::{
    AfterMatchSkip, EmptyMatchesMode, MatchRecognizeDefinition, MatchRecognizeMeasure,
    MatchRecognizeNamedExpression, MatchRecognizeNullOrdering,
    MatchRecognizeOutputContract, MatchRecognizeOutputSpec, MatchRecognizeSortDirection,
    MatchRecognizeSortExpr, Pattern, RowsPerMatch, Symbol, symbol_col_name,
};
use crate::planning::logical::{
    LogicalMatchOutput, LogicalMatchProgramInput, LogicalSymbolInput, MatchRecognize,
};
use crate::planning::{
    BoundMatchExpr, BoundMatchSpec, DefaultMatchRecognizePlanningContext,
    SymbolRelationships, plan_match_recognize_from_source,
};
use datafusion::arrow::datatypes::{Field, UnionFields, UnionMode};
use datafusion::logical_expr::{
    EmptyRelation, LogicalPlan, UserDefinedLogicalNodeCore, Volatility, create_udf, lit,
};
use std::sync::Arc;

fn union_type(mode: UnionMode) -> DataType {
    DataType::Union(
        UnionFields::from_iter([(
            0,
            Arc::new(Field::new("value", DataType::Int64, true)),
        )]),
        mode,
    )
}

fn union_expr() -> Expr {
    create_udf(
        "union_value",
        vec![],
        union_type(UnionMode::Dense),
        Volatility::Volatile,
        Arc::new(|_| unreachable!("planning must reject the type before execution")),
    )
    .call(vec![])
}

fn input() -> LogicalPlan {
    LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::empty()),
    })
}

fn source_spec() -> BoundMatchSpec {
    BoundMatchSpec {
        partition_by: vec![],
        order_by: vec![],
        source_rows_per_match: RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
        after_match_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Symbol(Symbol::Named("A".into())),
        symbols: vec!["A".into()],
        definitions: vec![],
        measures: vec![],
        output: MatchRecognizeOutputContract::Derived,
    }
}

fn assert_union_error<T: std::fmt::Debug>(result: Result<T>) {
    let error = result
        .expect_err("Arrow Union types must be rejected")
        .to_string();
    assert!(
        error.contains("does not support Arrow Union types"),
        "{error}"
    );
    assert!(
        error.contains("https://github.com/apache/arrow-rs/issues/11598"),
        "{error}"
    );
}

#[test]
fn every_nested_container_rejects_union_and_accepts_ordinary_types() -> Result<()> {
    validate_data_type(&DataType::Int64)?;
    for mode in [UnionMode::Dense, UnionMode::Sparse] {
        assert_union_error(validate_data_type(&union_type(mode)));
    }
    for value in [DataType::Int64, union_type(UnionMode::Dense)] {
        let supported = value == DataType::Int64;
        let field = Arc::new(Field::new("value", value.clone(), true));
        let entries = Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Arc::new(Field::new("key", DataType::Int64, false)),
                    Arc::clone(&field),
                ]
                .into(),
            ),
            false,
        ));
        for data_type in [
            DataType::List(Arc::clone(&field)),
            DataType::ListView(Arc::clone(&field)),
            DataType::LargeList(Arc::clone(&field)),
            DataType::LargeListView(Arc::clone(&field)),
            DataType::FixedSizeList(Arc::clone(&field), 1),
            DataType::Struct(vec![Arc::clone(&field)].into()),
            DataType::Map(entries, false),
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(value)),
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                field,
            ),
        ] {
            if supported {
                validate_data_type(&data_type)?;
            } else {
                assert_union_error(validate_data_type(&data_type));
            }
        }
    }
    Ok(())
}

#[test]
fn source_planning_rejects_computed_union_in_every_clause() {
    let expression = BoundMatchExpr::InputExpr(union_expr());
    let mut partition = source_spec();
    partition.partition_by = vec![expression.clone()];
    let mut order = source_spec();
    order.order_by = vec![MatchRecognizeSortExpr {
        expr: expression.clone(),
        direction: MatchRecognizeSortDirection::Asc,
        null_ordering: MatchRecognizeNullOrdering::Last,
    }];
    let mut define = source_spec();
    define.definitions = vec![MatchRecognizeDefinition {
        symbol: "A".into(),
        // A Boolean DEFINE must still reject the Union-valued child.
        predicate: BoundMatchExpr::InputExpr(union_expr().is_null()),
    }];
    let mut measures = source_spec();
    measures.measures = vec![MatchRecognizeMeasure {
        name: Some("m".into()),
        expression: expression.clone(),
    }];
    let mut output = source_spec();
    output.output = MatchRecognizeOutputContract::ExplicitNamedExpressions(vec![
        MatchRecognizeNamedExpression {
            name: "m".into(),
            expression,
        },
    ]);
    for spec in [partition, order, define, measures, output] {
        assert_union_error(plan_match_recognize_from_source(
            &mut DefaultMatchRecognizePlanningContext::new(),
            input(),
            spec,
        ));
    }
}

fn program() -> LogicalMatchProgramInput {
    LogicalMatchProgramInput {
        partition_by: vec![],
        order_by: vec![],
        after_skip: AfterMatchSkip::PastLastRow,
        pattern: Pattern::Symbol(Symbol::Named("A".into())),
        symbols: vec![LogicalSymbolInput::static_("A", lit(true))],
        match_aware: None,
        output: LogicalMatchOutput::rows(
            RowsPerMatch::AllRows(EmptyMatchesMode::Omit),
            MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
        ),
        symbol_relationships: SymbolRelationships::default(),
    }
}

fn prepared_input() -> Result<LogicalPlan> {
    Ok(LogicalPlan::EmptyRelation(EmptyRelation {
        produce_one_row: false,
        schema: Arc::new(DFSchema::from_unqualified_fields(
            vec![Field::new(symbol_col_name("A"), DataType::Boolean, false)].into(),
            Metadata::new(),
        )?),
    }))
}

#[test]
fn static_predicate_provenance_tolerates_pruned_source_columns() -> Result<()> {
    let missing_column = datafusion::logical_expr::col("pruned_source");
    let scalar = create_udf(
        "retained_scalar",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(|_| unreachable!("the predicate result is already materialized")),
    );
    let mut valid_program = program();
    valid_program.symbols = vec![LogicalSymbolInput::static_(
        "A",
        scalar.call(vec![missing_column.clone()]).is_null(),
    )];
    MatchRecognize::try_new(prepared_input()?, valid_program)?;

    let scalar = create_udf(
        "retained_scalar",
        vec![DataType::Int64, union_type(UnionMode::Dense)],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(|_| unreachable!("unsupported types must be rejected")),
    );
    let mut invalid_program = program();
    invalid_program.symbols = vec![LogicalSymbolInput::static_(
        "A",
        scalar.call(vec![missing_column, union_expr()]).is_null(),
    )];
    assert_union_error(MatchRecognize::try_new(prepared_input()?, invalid_program));
    Ok(())
}

#[test]
fn low_level_constructor_and_optimizer_rebuild_reject_union() -> Result<()> {
    let mut unsafe_program = program();
    unsafe_program.symbols =
        vec![LogicalSymbolInput::static_("A", union_expr().is_null())];
    assert_union_error(MatchRecognize::try_new(input(), unsafe_program));

    let input = prepared_input()?;
    let mut valid_program = program();
    valid_program.partition_by = vec![lit(1_i64)];
    let node = MatchRecognize::try_new(input.clone(), valid_program)?;
    assert_union_error(node.with_exprs_and_inputs(vec![union_expr()], vec![input]));
    Ok(())
}
