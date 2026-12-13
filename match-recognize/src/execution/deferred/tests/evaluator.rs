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

use datafusion::arrow::array::{Array, ArrayRef, Float64Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result, ScalarValue, config::ConfigOptions};
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
};
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, ColumnarValue, Operator, Volatility, create_udaf,
    create_udf,
};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::ScalarFunctionExpr;
use datafusion::physical_expr::aggregate::{AggregateExprBuilder, LoweredAggregate};
use datafusion::physical_expr::expressions::{BinaryExpr, Column, Literal};
use std::sync::{Arc, Mutex};

use super::{
    CandidateHistory, DeferredAggregateOperation, DeferredEvaluatorFactory,
    DeferredPredicateProgram,
};
use crate::core::{AbsoluteRow, MatchMetadataColumn, NavigationOffset, SymbolId};
use crate::execution::deferred::{
    DeferredMetadataColumnOwner, DeferredSchemaColumnPlan, HistorySource,
};
use crate::execution::matching::path::{PathNode, PathStep, Sym};
use crate::execution::storage::collection::BatchCollection;

type Inputs = Arc<Mutex<Vec<Vec<i64>>>>;

struct TestHarness {
    factory: DeferredEvaluatorFactory,
    collection: BatchCollection,
    inputs: Inputs,
}

impl TestHarness {
    fn with_lookahead(self, rows: usize) -> Self {
        self.with_halo(0, rows)
    }

    fn with_halo(mut self, lookbehind: usize, lookahead: usize) -> Self {
        let p = Arc::get_mut(&mut self.factory.program).expect("unshared test program");
        for pred in p.predicates.iter_mut().flatten() {
            pred.max_lookbehind_rows = NavigationOffset::try_new(lookbehind).unwrap();
            pred.max_lookahead_rows = NavigationOffset::try_new(lookahead).unwrap();
        }
        self
    }
}

fn test_case(
    prices: Vec<i64>,
    expected: Vec<i64>,
    volatile: bool,
) -> Result<TestHarness> {
    case_with_aggregate(
        prices,
        Arc::new(Int64Array::from(expected)),
        volatile,
        datafusion::functions_aggregate::sum::sum_udaf(),
        Arc::new(Column::new("s", 0)),
    )
}

fn case_with_aggregate(
    prices: Vec<i64>,
    expected: ArrayRef,
    volatile: bool,
    function: Arc<AggregateUDF>,
    lhs: Arc<dyn PhysicalExpr>,
) -> Result<TestHarness> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("price", DataType::Int64, false),
        Field::new("expected", expected.data_type().clone(), false),
    ]));
    let history = Arc::new(Schema::new(vec![
        schema.field(0).clone(),
        schema.field(1).clone(),
        MatchMetadataColumn::PathId.arrow_field().as_ref().clone(),
    ]));
    let collection = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(prices)), expected],
        )?],
        schema,
    )?;
    let inputs = Arc::new(Mutex::new(Vec::new()));
    let counts = Arc::clone(&inputs);
    let utf = create_udf(
        "record_price",
        vec![DataType::Int64],
        DataType::Int64,
        if volatile {
            Volatility::Volatile
        } else {
            Volatility::Immutable
        },
        Arc::new(move |args: &[ColumnarValue]| {
            let ColumnarValue::Array(array) = &args[0] else {
                unreachable!("price column")
            };
            let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
            counts.lock().unwrap().push(values.values().to_vec());
            Ok(args[0].clone())
        }),
    );
    let input: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "record_price",
        Arc::new(utf),
        vec![Arc::new(Column::new("price", 0))],
        Arc::new(history.field(0).clone()),
        Arc::new(ConfigOptions::new()),
    ));
    let aggregate = Arc::new(
        AggregateExprBuilder::new(function, vec![input])
            .schema(Arc::clone(&history))
            .alias("s")
            .build()?,
    );
    let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        lhs,
        Operator::Eq,
        Arc::new(Column::new("expected", 1)),
    ));
    let result = Arc::new(Schema::new(vec![
        aggregate.field(),
        Arc::new(history.field(1).clone()),
    ]));
    let op = DeferredAggregateOperation::new(LoweredAggregate {
        aggregate,
        filter: None,
        order_bys: Vec::new(),
    });
    let history = DeferredSchemaColumnPlan::try_new_history(
        history,
        vec![
            HistorySource::Input(0),
            HistorySource::Input(1),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::PathId,
            )),
        ],
    )?;
    let factory = DeferredEvaluatorFactory::try_new(
        history,
        vec![op],
        DeferredPredicateProgram {
            expressions: vec![None, Some(predicate)],
            schema: result,
            extra_columns: vec![1],
        },
        &[None, Some("A".to_owned())],
    )?;
    Ok(TestHarness {
        factory,
        collection,
        inputs,
    })
}

fn path(row: usize, parent: Option<u32>, depth: u32) -> PathNode {
    PathNode {
        step: PathStep {
            row: AbsoluteRow::new(row as u64),
            sym: Sym::from_index(1),
            excluded: false,
        },
        prev: parent,
        depth,
    }
}

fn memory(bytes: usize) -> (Arc<dyn MemoryPool>, MemoryReservation) {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(bytes));
    let memory = MemoryConsumer::new("candidate-history-test").register(&pool);
    (pool, memory)
}

fn verdict(
    history: &mut CandidateHistory,
    test_case: &TestHarness,
    arena: &[PathNode],
    node: u32,
    end: usize,
) -> Result<bool> {
    verdict_in(history, test_case, arena, node, 0..end)
}

fn verdict_in(
    h: &mut CandidateHistory,
    tc: &TestHarness,
    arena: &[PathNode],
    node: u32,
    part: std::ops::Range<usize>,
) -> Result<bool> {
    h.begin(node, SymbolId::try_new(1, 2).unwrap(), 1)?;
    let mut checkpoints = 0;
    loop {
        let mut work = 0;
        let mut tick = |n: usize| -> Result<()> {
            work += n;
            Ok(())
        };
        let ans = h.advance(&tc.collection, arena, 0, part.start, part.end, &mut tick)?;
        assert!(work > 0);
        checkpoints += 1;
        if let Some(accepted) = ans {
            assert!(checkpoints > 2);
            return Ok(accepted);
        }
    }
}

#[test]
fn candidate_history_forks_reuse_volatile_arguments_and_reject_stale_indices()
-> Result<()> {
    let f = test_case(
        vec![5, 2, 3, 9, 1, 10, 8, 1],
        vec![5, 7, 8, 999, 9, 17, 0, 26],
        true,
    )?;
    let (pool, memory) = memory(8 << 20);
    let mut h = f.factory.candidate_history(&memory)?;
    let mut nodes = vec![
        path(0, None, 0),
        path(1, Some(0), 1),
        path(2, Some(0), 1),
        path(3, Some(2), 2),
    ];
    for (node, expected) in [(0, true), (1, true), (2, true), (3, false)] {
        assert_eq!(verdict(&mut h, &f, &nodes, node, 8)?, expected);
    }
    nodes[3] = path(4, Some(2), 2);
    assert!(verdict(&mut h, &f, &nodes, 3, 8)?);
    h.discard(2);
    nodes.truncate(2);
    nodes.push(path(5, Some(1), 2));
    assert!(verdict(&mut h, &f, &nodes, 2, 8)?);
    // One local transition between history checks shares its checked grandparent.
    nodes.extend([path(6, Some(2), 3), path(7, Some(3), 4)]);
    assert!(verdict(&mut h, &f, &nodes, 4, 8)?);
    assert_eq!(
        f.inputs
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
        [5, 2, 3, 9, 1, 10, 8, 1]
    );
    assert!(h.replayed_rows() > 0);
    assert_eq!(h.gathered_rows(), 8);
    drop(h);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn candidate_history_bounds_native_calls_and_keeps_proposed_scalar_before_lookahead()
-> Result<()> {
    let prices = (1..=140).collect::<Vec<i64>>();
    let mut expected = vec![0; prices.len()];
    expected[119] = prices[..138].iter().sum();
    let f = test_case(prices, expected, false)?.with_lookahead(30);
    let (_, memory) = memory(16 << 20);
    let mut h = f.factory.candidate_history(&memory)?;
    let nodes = (0..120)
        .map(|i| path(i, (i as u32).checked_sub(1), i as u32))
        .collect::<Vec<_>>();
    assert!(verdict(&mut h, &f, &nodes, 119, 138)?);
    assert_eq!(h.gathered_rows(), 138);
    let calls = f.inputs.lock().unwrap();
    assert!(calls.len() >= 3 && calls.iter().all(|x| x.len() <= 64));
    assert_eq!(
        calls.iter().flatten().copied().collect::<Vec<_>>(),
        (1..=138).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn candidate_history_denies_unadmitted_state_and_cancels_private_work() -> Result<()> {
    let f = test_case(vec![1, 2], vec![1, 3], true)?;
    let (_, denied) = memory(0);
    assert!(f.factory.candidate_history(&denied).is_err());
    let (pool, reservation) = memory(1 << 20);
    let mut h = f.factory.candidate_history(&reservation)?;
    let resident = pool.reserved();
    h.begin(0, SymbolId::try_new(1, 2).unwrap(), 1)?;
    let nodes = [path(0, None, 0)];
    while pool.reserved() <= resident {
        assert_eq!(
            h.advance(&f.collection, &nodes, 0, 0, 2, &mut |_| Ok(()))?,
            None
        );
    }
    drop(h);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn candidate_history_truncates_volatile_prefixes_and_releases_memory() -> Result<()> {
    let rows = 137;
    let f = test_case(vec![1; rows], (1..=rows as i64).collect(), true)?;
    let (pool, reservation) = memory(16 << 20);
    let mut h = f.factory.candidate_history(&reservation)?;
    let nodes = (0..rows)
        .map(|i| path(i, (i as u32).checked_sub(1), i as u32))
        .collect::<Vec<_>>();
    for i in 0..rows {
        assert!(verdict(&mut h, &f, &nodes, i as u32, rows)?);
    }
    assert_eq!(h.gathered_rows(), rows as u64);
    assert_eq!(h.replayed_rows(), 0);
    let peak = pool.reserved();
    h.truncate(rows / 2);
    assert!(pool.reserved() < peak);
    // Reusing a truncated arena index must gather its volatile inputs again.
    let gathered = h.gathered_rows();
    assert!(verdict(&mut h, &f, &nodes, (rows / 2) as u32, rows)?);
    assert_eq!(h.gathered_rows(), gathered + 1);
    drop(h);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

// The scalar result of this opaque UDAF distinguishes two legal native update
// groupings by floating rounding. A branch must replay the original grouping.
#[derive(Debug, Default)]
struct BatchFloatSum(f64);

impl Accumulator for BatchFloatSum {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let input = values[0].as_any().downcast_ref::<Int64Array>().unwrap();
        self.0 += input.iter().flatten().map(|v| v as f64).sum::<f64>();
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.0 as i64)))
    }

    fn size(&self) -> usize {
        size_of::<Self>()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Float64(Some(self.0))])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let partials = states[0].as_any().downcast_ref::<Float64Array>().unwrap();
        self.0 += partials.iter().flatten().sum::<f64>();
        Ok(())
    }
}

#[test]
fn candidate_history_replays_opaque_udaf_update_boundaries() -> Result<()> {
    let native = Arc::new(create_udaf(
        "batch_float_sum",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::new(BatchFloatSum::default()))),
        Arc::new(vec![DataType::Float64]),
    ));
    let large = 1_i64 << 53;
    let f = case_with_aggregate(
        vec![large, 1, -large, 4, 6],
        Arc::new(Int64Array::from(vec![large, 0, 1, 4, 7])),
        false,
        native,
        Arc::new(Column::new("s", 0)),
    )?;
    let (_, memory) = memory(8 << 20);
    let mut history = f.factory.candidate_history(&memory)?;
    // Node 1 is a local transition. Node 3 switches to an independent history,
    // so the last fork must rebuild nodes 0..2 before extending with node 4.
    let nodes = [
        path(0, None, 0),
        path(1, Some(0), 1),
        path(2, Some(1), 2),
        path(3, None, 0),
        path(4, Some(2), 3),
    ];
    for node in [0, 2, 3, 4] {
        assert!(verdict(&mut history, &f, &nodes, node, 5)?, "node {node}");
    }
    assert_eq!(
        *f.inputs.lock().unwrap(),
        vec![
            vec![large],
            vec![1, -large],
            vec![4],
            vec![large],
            vec![1, -large],
            vec![6]
        ]
    );
    assert_eq!(history.replayed_rows(), 3);
    Ok(())
}

#[test]
fn candidate_history_reconstructs_volatile_rows_with_lookahead() -> Result<()> {
    let f = test_case(vec![1, 2, 3], vec![3, 6, 0], true)?.with_lookahead(1);
    let (_, memory) = memory(8 << 20);
    let mut history = f.factory.candidate_history(&memory)?;
    let path = [path(0, None, 0), path(1, Some(0), 1)];
    assert!(verdict(&mut history, &f, &path, 0, 3)?);
    assert!(verdict(&mut history, &f, &path, 1, 3)?);
    // First check has one selected and one following row. The second has two
    // selected and one following row; only its selected parent is replayed.
    assert_eq!(history.gathered_rows(), 5);
    assert_eq!(
        *f.inputs.lock().unwrap(),
        [vec![1], vec![2], vec![1, 2], vec![3]]
    );
    Ok(())
}

#[test]
fn positive_lookahead_accepts_candidates_without_retaining_update_boundaries()
-> Result<()> {
    let (_, memory) = memory(8 << 20);
    let nodes = [path(0, None, 0), path(1, Some(0), 1), path(2, Some(1), 2)];
    for volatile in [false, true] {
        let f =
            test_case(vec![1, 2, 3, 4], vec![3, 6, 10, 0], volatile)?.with_lookahead(1);
        let mut history = f.factory.candidate_history(&memory)?;
        for node in 0..3 {
            assert!(verdict(&mut history, &f, &nodes, node, 4)?);
            assert_eq!(history.boundary_storage(), (0, 0));
        }
    }
    Ok(())
}

#[test]
fn candidate_history_materializes_only_the_proposed_scalar_under_a_tight_pool()
-> Result<()> {
    use crate::execution::common::progress::COARSE_WORK_BATCH_SIZE;

    let width = COARSE_WORK_BATCH_SIZE;
    let rows = width + 2;
    let jumbo = "x".repeat(1 << 20);
    let labels = StringArray::from_iter_values((0..rows).map(|row| {
        if row + 1 == width {
            jumbo.as_str()
        } else if row == width {
            "chosen"
        } else {
            "other"
        }
    }));
    let f = case_with_aggregate(
        vec![1; rows],
        Arc::new(labels),
        false,
        datafusion::functions_aggregate::sum::sum_udaf(),
        Arc::new(Literal::new(ScalarValue::Utf8(Some("chosen".into())))),
    )?
    .with_lookahead(1);
    let nodes = (0..rows)
        .map(|i| path(i, (i as u32).checked_sub(1), i as u32))
        .collect::<Vec<_>>();
    // One MiB fits in the gathered batch. Copying its last label into a
    // predicate scalar would require another MiB while that batch is live.
    let (pool, reservation) = memory(3 << 19);
    for candidate in [width, width - 1] {
        let mut history = f.factory.candidate_history(&reservation)?;
        let result = verdict(&mut history, &f, &nodes, candidate as u32, rows);
        if candidate == width {
            // Neither the jumbo predecessor nor the following "other" is the
            // proposed row. The predicate must receive the small "chosen" value.
            assert!(result?);
        } else {
            // The identical jumbo value is a real cost when it is proposed.
            assert!(
                matches!(result, Err(DataFusionError::ResourcesExhausted(_))),
                "{result:?}"
            );
        }
        drop(history);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn deferred_preparation_checks_filters_and_argument_types() -> Result<()> {
    use datafusion::physical_expr::expressions::CastExpr;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "price",
        DataType::Int64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![7]))],
    )?;
    let history = Arc::new(Schema::new(vec![
        Arc::clone(&schema.fields()[0]),
        MatchMetadataColumn::PathId.arrow_field(),
    ]));
    let price: Arc<dyn PhysicalExpr> = Arc::new(Column::new("price", 0));
    let sum = Arc::new(
        AggregateExprBuilder::new(
            datafusion::functions_aggregate::sum::sum_udaf(),
            vec![Arc::clone(&price)],
        )
        .schema(Arc::clone(&history))
        .alias("s")
        .build()?,
    );
    let invalid_cast: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(
        Arc::new(Literal::new(ScalarValue::Utf8(Some("not_an_int".into())))),
        DataType::Int64,
        None,
    ));
    let wrong_type: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "wrong_type",
        Arc::new(create_udf(
            "wrong_type",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(|_| Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))),
        )),
        vec![Arc::clone(&price)],
        Arc::clone(&schema.fields()[0]),
        Arc::new(ConfigOptions::new()),
    ));
    // DataFusion checks UDF return types in debug builds. Release reaches the
    // Deferred argument check with exactly the same declared and actual types.
    let wrong_type_error = if cfg!(debug_assertions) {
        "Function 'wrong_type' returned value of type 'Boolean' while the following type was promised at planning time and expected: 'Int64'"
    } else {
        "column types must match schema types, expected Int64 but found Boolean at column index 0"
    };
    for (filter, argument, expected) in [
        (None, Arc::clone(&invalid_cast), "not_an_int"),
        (None, wrong_type, wrong_type_error),
        // Non-Boolean SQL FILTER masks are rejected immediately before
        // evaluating operation arguments.
        (
            Some(Arc::clone(&price)),
            invalid_cast,
            "expected Boolean filter mask",
        ),
    ] {
        let mut operation = DeferredAggregateOperation::new(LoweredAggregate {
            aggregate: Arc::clone(&sum),
            filter,
            order_bys: Vec::new(),
        });
        operation.input_exprs = vec![argument];
        let plan = DeferredSchemaColumnPlan::try_new_history(
            Arc::clone(&history),
            vec![
                HistorySource::Input(0),
                HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                    MatchMetadataColumn::PathId,
                )),
            ],
        )?;
        let factory = DeferredEvaluatorFactory::try_new(
            plan,
            vec![operation],
            DeferredPredicateProgram {
                expressions: vec![None, None],
                schema: Arc::new(Schema::new(vec![sum.field()])),
                extra_columns: vec![],
            },
            &[None, Some("A".into())],
        )?;
        let test_case = TestHarness {
            factory,
            collection: BatchCollection::try_new(
                vec![batch.clone()],
                Arc::clone(&schema),
            )?,
            inputs: Arc::default(),
        };
        let (pool, reservation) = memory(1 << 20);
        let mut candidate = test_case.factory.candidate_history(&reservation)?;
        let error =
            verdict(&mut candidate, &test_case, &[path(0, None, 0)], 0, 1).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        drop(candidate);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn candidate_history_bounds_lookbehind_chunks_clamps_partition_and_skips_boundaries()
-> Result<()> {
    let prices: Vec<i64> = (1..=140).collect();
    let mut expected = vec![0; prices.len()];
    // Partition 10..140, match 85..=90, lookbehind=80 clamps to 10 (75 rows), lookahead=10.
    expected[90] = prices[10..101].iter().sum();
    let nodes: Vec<_> = (0..6)
        .map(|i| path(85 + i, (i as u32).checked_sub(1), i as u32))
        .collect();
    for volatile in [false, true] {
        let f = test_case(prices.clone(), expected.clone(), volatile)?.with_halo(80, 10);
        let (pool, memory) = memory(16 << 20);
        let mut h = f.factory.candidate_history(&memory)?;
        assert!(verdict_in(&mut h, &f, &nodes, 5, 10..140)?);
        assert_eq!((h.gathered_rows(), h.boundary_storage()), (91, (0, 0)));
        let calls = f.inputs.lock().unwrap();
        assert!(calls.iter().map(Vec::len).eq([64, 11, 6, 10]));
        assert!(calls.iter().flatten().copied().eq(11..=101));
        drop(calls);
        drop(h);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

fn path_sym(row: usize, sym: usize, parent: Option<u32>, depth: u32) -> PathNode {
    PathNode {
        step: PathStep {
            row: AbsoluteRow::new(row as u64),
            sym: Sym::from_index(sym),
            excluded: false,
        },
        prev: parent,
        depth,
    }
}

fn verdict_for_symbol(
    h: &mut CandidateHistory,
    tc: &TestHarness,
    arena: &[PathNode],
    node: u32,
    sym: SymbolId,
    end: usize,
) -> Result<bool> {
    h.begin(node, sym, 1)?;
    loop {
        let mut work = 0;
        let mut tick = |n: usize| -> Result<()> {
            work += n;
            Ok(())
        };
        let ans = h.advance(&tc.collection, arena, 0, 0, end, &mut tick)?;
        assert!(work > 0);
        if let Some(accepted) = ans {
            return Ok(accepted);
        }
    }
}

fn two_symbol_filtered_case(
    prices: Vec<i64>,
    expected: Vec<i64>,
    volatile: bool,
    function: Arc<AggregateUDF>,
    a_deferred: bool,
) -> Result<(TestHarness, SymbolId, SymbolId)> {
    let sym_a = SymbolId::try_new(1, 3).unwrap();
    let sym_b = SymbolId::try_new(2, 3).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("price", DataType::Int64, false),
        Field::new("expected", DataType::Int64, false),
    ]));
    let history = Arc::new(Schema::new(vec![
        schema.field(0).clone(),
        schema.field(1).clone(),
        MatchMetadataColumn::PathId.arrow_field().as_ref().clone(),
        Field::new("is_a", DataType::Boolean, true),
        Field::new("is_b", DataType::Boolean, true),
    ]));
    let collection = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(prices)),
                Arc::new(Int64Array::from(expected)),
            ],
        )?],
        schema,
    )?;
    let inputs = Arc::new(Mutex::new(Vec::new()));
    let counts = Arc::clone(&inputs);
    let udf = create_udf(
        "record_price_ab",
        vec![DataType::Int64],
        DataType::Int64,
        if volatile {
            Volatility::Volatile
        } else {
            Volatility::Immutable
        },
        Arc::new(move |args: &[ColumnarValue]| {
            let ColumnarValue::Array(array) = &args[0] else {
                unreachable!("price column")
            };
            let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
            counts.lock().unwrap().push(values.values().to_vec());
            Ok(args[0].clone())
        }),
    );
    let input: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
        "record_price_ab",
        Arc::new(udf),
        vec![Arc::new(Column::new("price", 0))],
        Arc::new(history.field(0).clone()),
        Arc::new(ConfigOptions::new()),
    ));
    let mk_op = |alias: &str, filter_col: &str, filter_idx: usize| -> Result<_> {
        let aggregate = Arc::new(
            AggregateExprBuilder::new(Arc::clone(&function), vec![Arc::clone(&input)])
                .schema(Arc::clone(&history))
                .alias(alias)
                .build()?,
        );
        Ok(DeferredAggregateOperation::new(LoweredAggregate {
            aggregate,
            filter: Some(Arc::new(Column::new(filter_col, filter_idx))),
            order_bys: Vec::new(),
        }))
    };
    let (operations, expressions, fields, extra_columns) = if a_deferred {
        let op_a = mk_op("sa", "is_a", 3)?;
        let op_b = mk_op("sb", "is_b", 4)?;
        let pred_a: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("sa", 0)),
            Operator::Eq,
            Arc::new(Column::new("expected", 2)),
        ));
        let pred_b: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("sb", 1)),
            Operator::Eq,
            Arc::new(Column::new("expected", 2)),
        ));
        let fields = vec![
            op_a.lowered.aggregate.field(),
            op_b.lowered.aggregate.field(),
            Arc::new(history.field(1).clone()),
        ];
        (
            vec![op_a, op_b],
            vec![None, Some(pred_a), Some(pred_b)],
            fields,
            vec![1],
        )
    } else {
        let op_a = mk_op("sa", "is_a", 3)?;
        let pred_b: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("sa", 0)),
            Operator::Eq,
            Arc::new(Column::new("expected", 1)),
        ));
        let fields = vec![
            op_a.lowered.aggregate.field(),
            Arc::new(history.field(1).clone()),
        ];
        (vec![op_a], vec![None, None, Some(pred_b)], fields, vec![1])
    };
    let plan = DeferredSchemaColumnPlan::try_new_history(
        history,
        vec![
            HistorySource::Input(0),
            HistorySource::Input(1),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
                MatchMetadataColumn::PathId,
            )),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Classifier(sym_a)),
            HistorySource::Encoded(DeferredMetadataColumnOwner::Classifier(sym_b)),
        ],
    )?;
    let factory = DeferredEvaluatorFactory::try_new(
        plan,
        operations,
        DeferredPredicateProgram {
            expressions,
            schema: Arc::new(Schema::new(fields)),
            extra_columns,
        },
        &[None, Some("A".to_owned()), Some("B".to_owned())],
    )?;
    Ok((
        TestHarness {
            factory,
            collection,
            inputs,
        },
        sym_a,
        sym_b,
    ))
}

#[test]
fn excluded_sibling_proposals_reuse_parent_for_grouping_invariant_aggregates()
-> Result<()> {
    let n = 32usize;
    let prices: Vec<i64> = (1..=n as i64).collect();
    let expected_accept: Vec<i64> =
        (0..n).map(|k| prices[..k].iter().sum::<i64>()).collect();
    let expected_reject = vec![-1i64; n];

    for (accepting, expected) in [(true, expected_accept), (false, expected_reject)] {
        let (tc, _sym_a, sym_b) = two_symbol_filtered_case(
            prices.clone(),
            expected,
            false,
            datafusion::functions_aggregate::sum::sum_udaf(),
            false,
        )?;
        let (pool, reservation) = memory(8 << 20);
        let mut h = tc.factory.candidate_history(&reservation)?;
        let mut nodes = vec![path_sym(0, 1, None, 0)];
        let mut last_a = 0u32;
        for row in 1..n {
            let b_idx = nodes.len() as u32;
            nodes.push(path_sym(row, 2, Some(last_a), row as u32));
            assert_eq!(
                verdict_for_symbol(&mut h, &tc, &nodes, b_idx, sym_b, n)?,
                accepting
            );
            if !accepting {
                h.discard(b_idx);
                nodes.pop();
            }
            let next_a = nodes.len() as u32;
            nodes.push(path_sym(row, 1, Some(last_a), row as u32));
            last_a = next_a;
        }
        // First check gathers [A0, B1] (2 rows); each subsequent sibling reuses
        // its A parent and gathers only [A_{k-1}, B_k] (2 rows) in 3 trace visits.
        assert_eq!(h.gathered_rows(), (2 * (n - 1)) as u64);
        assert_eq!(h.replayed_rows(), 0);
        assert_eq!(h.trace_visits(), (3 * (n - 1) - 1) as u64);

        // Truncating past the last reused parent invalidates live state.
        let before = h.gathered_rows();
        h.truncate(0);
        let b_idx = nodes.len() as u32;
        nodes.push(path_sym(n - 1, 2, Some(last_a), n as u32));
        let _ = verdict_for_symbol(&mut h, &tc, &nodes, b_idx, sym_b, n)?;
        assert_eq!(h.gathered_rows(), before + (n + 1) as u64);
        drop(h);
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[test]
fn excluded_sibling_opaque_and_volatile_aggregates_preserve_exact_grouping() -> Result<()>
{
    let native = Arc::new(create_udaf(
        "batch_float_sum_sibling",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::new(BatchFloatSum::default()))),
        Arc::new(vec![DataType::Float64]),
    ));
    let large = 1_i64 << 53;
    // Exact update_batch([1, large, -large]) evaluates ((1 + large) - large) = 0,
    // whereas splitting at A0 into [1]; [large, -large] would produce 1 + 0 = 1.
    let (tc, _sym_a, sym_b) = two_symbol_filtered_case(
        vec![1, large, -large, 0],
        vec![0, 1, 0, 0],
        false,
        native,
        false,
    )?;
    let (pool, reservation) = memory(8 << 20);
    let mut h = tc.factory.candidate_history(&reservation)?;
    let nodes = [
        path_sym(0, 1, None, 0),
        path_sym(1, 2, Some(0), 1),
        path_sym(1, 1, Some(0), 1),
        path_sym(2, 1, Some(2), 2),
        path_sym(3, 2, Some(3), 3),
    ];
    assert!(verdict_for_symbol(&mut h, &tc, &nodes, 1, sym_b, 4)?);
    assert!(verdict_for_symbol(&mut h, &tc, &nodes, 4, sym_b, 4)?);
    assert_eq!(
        *tc.inputs.lock().unwrap(),
        vec![vec![1], vec![1, large, -large]]
    );
    drop(h);
    assert_eq!(pool.reserved(), 0);

    // Volatile aggregates must not save or reuse deltas under an A parent on a
    // rejected or unrelated B sibling.
    let (tc_v, _sym_a, sym_b) = two_symbol_filtered_case(
        vec![5, 7, 11],
        vec![0, -1, 12],
        true,
        datafusion::functions_aggregate::sum::sum_udaf(),
        false,
    )?;
    let (pool_v, res_v) = memory(8 << 20);
    let mut h_v = tc_v.factory.candidate_history(&res_v)?;
    let mut nodes_v = vec![path_sym(0, 1, None, 0), path_sym(1, 2, Some(0), 1)];
    assert!(!verdict_for_symbol(&mut h_v, &tc_v, &nodes_v, 1, sym_b, 3)?);
    h_v.discard(1);
    nodes_v.pop();
    nodes_v.push(path_sym(1, 1, Some(0), 1));
    nodes_v.push(path_sym(2, 2, Some(1), 2));
    assert!(verdict_for_symbol(&mut h_v, &tc_v, &nodes_v, 2, sym_b, 3)?);
    assert_eq!(*tc_v.inputs.lock().unwrap(), vec![vec![5], vec![5, 7]]);
    drop(h_v);
    assert_eq!(pool_v.reserved(), 0);
    Ok(())
}

#[test]
fn alternating_deferred_symbols_keep_per_symbol_state_and_boundaries() -> Result<()> {
    let n = 32usize;
    let prices: Vec<i64> = (1..=n as i64).collect();
    let mut sum_a = 0i64;
    let mut sum_b = 0i64;
    let expected: Vec<i64> = prices
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if i % 2 == 0 {
                sum_a += p;
                sum_a
            } else {
                sum_b += p;
                sum_b
            }
        })
        .collect();
    let (tc, sym_a, sym_b) = two_symbol_filtered_case(
        prices,
        expected,
        false,
        datafusion::functions_aggregate::sum::sum_udaf(),
        true,
    )?;
    let (pool, reservation) = memory(8 << 20);
    let mut h = tc.factory.candidate_history(&reservation)?;
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let sym_idx = if i % 2 == 0 { 1 } else { 2 };
        let sym = if i % 2 == 0 { sym_a } else { sym_b };
        nodes.push(path_sym(i, sym_idx, (i as u32).checked_sub(1), i as u32));
        assert!(verdict_for_symbol(&mut h, &tc, &nodes, i as u32, sym, n)?);
    }
    // Row 0 gathers 1 row, row 1 gathers 2 rows, each later alternating step
    // reuses its own symbol's last node (2 rows gathered, 3 trace visits).
    assert_eq!(h.gathered_rows(), (2 * n - 1) as u64);
    assert_eq!(h.replayed_rows(), 0);
    assert_eq!(h.trace_visits(), (3 * n - 3) as u64);
    assert_eq!(h.boundary_storage().0, n);
    h.truncate(n / 2);
    assert_eq!(h.boundary_storage().0, n / 2);
    drop(h);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
