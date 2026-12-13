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

fn recording_price_setup(
    prices: Vec<i64>,
    expected: ArrayRef,
    volatile: bool,
    extra_history_fields: Vec<Field>,
) -> Result<(BatchCollection, Arc<Schema>, Inputs, Arc<dyn PhysicalExpr>)> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("price", DataType::Int64, false),
        Field::new("expected", expected.data_type().clone(), false),
    ]));
    let mut history_fields = vec![
        schema.field(0).clone(),
        schema.field(1).clone(),
        MatchMetadataColumn::PathId.arrow_field().as_ref().clone(),
    ];
    history_fields.extend(extra_history_fields);
    let history = Arc::new(Schema::new(history_fields));
    let collection = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(prices)), expected],
        )?],
        schema,
    )?;
    let inputs = Arc::new(Mutex::new(Vec::new()));
    let counts = Arc::clone(&inputs);
    let udf = create_udf(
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
        Arc::new(udf),
        vec![Arc::new(Column::new("price", 0))],
        Arc::new(history.field(0).clone()),
        Arc::new(ConfigOptions::new()),
    ));
    Ok((collection, history, inputs, input))
}

fn aggregate_case(
    prices: Vec<i64>,
    expected: ArrayRef,
    volatile: bool,
    function: Arc<AggregateUDF>,
    lhs: Arc<dyn PhysicalExpr>,
    symbol_count: usize,
) -> Result<(TestHarness, Vec<SymbolId>)> {
    let (collection, history, inputs, input) =
        recording_price_setup(prices, expected, volatile, Vec::new())?;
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
    let mut expressions = vec![None];
    let mut names = vec![None];
    let mut symbols = Vec::with_capacity(symbol_count);
    for idx in 1..=symbol_count {
        expressions.push(Some(Arc::clone(&predicate)));
        names.push(Some(if symbol_count == 1 {
            "A".to_owned()
        } else {
            format!("S{idx}")
        }));
        symbols.push(SymbolId::try_new(idx, symbol_count + 1).unwrap());
    }
    let factory = DeferredEvaluatorFactory::try_new(
        history,
        vec![op],
        DeferredPredicateProgram {
            expressions,
            schema: result,
            extra_columns: vec![1],
        },
        &names,
    )?;
    Ok((
        TestHarness {
            factory,
            collection,
            inputs,
        },
        symbols,
    ))
}

fn case_with_aggregate(
    prices: Vec<i64>,
    expected: ArrayRef,
    volatile: bool,
    function: Arc<AggregateUDF>,
    lhs: Arc<dyn PhysicalExpr>,
) -> Result<TestHarness> {
    Ok(aggregate_case(prices, expected, volatile, function, lhs, 1)?.0)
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

fn path(row: usize, parent: Option<u32>, depth: u32) -> PathNode {
    path_sym(row, 1, parent, depth)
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
    verdict_step(
        h,
        tc,
        arena,
        node,
        SymbolId::try_new(1, 2).unwrap(),
        1,
        part,
    )
}

fn verdict_step(
    h: &mut CandidateHistory,
    tc: &TestHarness,
    arena: &[PathNode],
    node: u32,
    sym: SymbolId,
    match_number: u64,
    part: std::ops::Range<usize>,
) -> Result<bool> {
    h.begin(node, sym, match_number)?;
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
struct BatchFloatSum {
    sum: f64,
    payload: Vec<u8>,
    payload_bytes: usize,
}

impl BatchFloatSum {
    fn with_payload(payload_bytes: usize) -> Self {
        Self {
            sum: 0.0,
            payload: Vec::new(),
            payload_bytes,
        }
    }
}

impl Accumulator for BatchFloatSum {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let input = values[0].as_any().downcast_ref::<Int64Array>().unwrap();
        self.sum += input.iter().flatten().map(|v| v as f64).sum::<f64>();
        if self.payload_bytes > 0 && self.payload.is_empty() {
            self.payload = vec![0u8; self.payload_bytes];
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.sum as i64)))
    }

    fn size(&self) -> usize {
        size_of::<Self>() + self.payload.capacity()
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Float64(Some(self.sum))])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let partials = states[0].as_any().downcast_ref::<Float64Array>().unwrap();
        self.sum += partials.iter().flatten().sum::<f64>();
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

fn two_symbol_filtered_case(
    prices: Vec<i64>,
    expected: Vec<i64>,
    volatile: bool,
    function: Arc<AggregateUDF>,
    a_deferred: bool,
) -> Result<(TestHarness, SymbolId, SymbolId)> {
    let sym_a = SymbolId::try_new(1, 3).unwrap();
    let sym_b = SymbolId::try_new(2, 3).unwrap();
    let (collection, history, inputs, input) = recording_price_setup(
        prices,
        Arc::new(Int64Array::from(expected)),
        volatile,
        vec![
            Field::new("is_a", DataType::Boolean, true),
            Field::new("is_b", DataType::Boolean, true),
        ],
    )?;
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
fn excluded_sibling_parent_reuse_and_exact_grouping_transcript() -> Result<()> {
    let mut transcript = Vec::new();
    let n = 32usize;
    let prices: Vec<i64> = (1..=n as i64).collect();
    let expected_accept: Vec<i64> =
        (0..n).map(|k| prices[..k].iter().sum::<i64>()).collect();
    for (accepting, expected) in [(true, expected_accept), (false, vec![-1; n])] {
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
        let mut sample = Vec::new();
        for row in 1..n {
            let b_idx = nodes.len() as u32;
            nodes.push(path_sym(row, 2, Some(last_a), row as u32));
            let g0 = h.gathered_rows();
            let ok = verdict_step(&mut h, &tc, &nodes, b_idx, sym_b, 1, 0..n)?;
            assert_eq!(ok, accepting);
            if !ok {
                h.discard(b_idx);
                nodes.pop();
            }
            if row <= 2 {
                sample.push(format!("r{row}(n{b_idx})=+{}", h.gathered_rows() - g0));
            }
            let next_a = nodes.len() as u32;
            nodes.push(path_sym(row, 1, Some(last_a), row as u32));
            last_a = next_a;
        }
        assert_eq!(h.gathered_rows(), (2 * (n - 1)) as u64);
        assert_eq!(h.trace_visits(), (3 * (n - 1) - 1) as u64);
        let (g0, r0, b0, t0) = (
            h.gathered_rows(),
            h.replayed_rows(),
            h.boundary_searches,
            h.truncate_scans,
        );
        h.truncate(0);
        let b_idx = nodes.len() as u32;
        nodes.push(path_sym(n - 1, 2, Some(last_a), n as u32));
        let ok = verdict_step(&mut h, &tc, &nodes, b_idx, sym_b, 1, 0..n)?;
        transcript.push(format!(
            "sum_a ({}, n={n}): {} -> total={g0} replayed={r0} bsearch={b0} tscan={t0}; truncate(0) -> tscan={} gathered=+{} ({})",
            if accepting { "accept" } else { "reject+discard" },
            sample.join(" "),
            h.truncate_scans,
            h.gathered_rows() - g0,
            if ok { "accept" } else { "reject" },
        ));
        drop(h);
        assert_eq!(pool.reserved(), 0);
    }

    let opaque = Arc::new(create_udaf(
        "batch_float_sum_sibling",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::new(BatchFloatSum::default()))),
        Arc::new(vec![DataType::Float64]),
    ));
    let large = 1_i64 << 53;
    let (tc_o, _sym_a, sym_b) = two_symbol_filtered_case(
        vec![1, large, -large, 0],
        vec![0, 1, 0, 0],
        false,
        opaque,
        false,
    )?;
    let (pool_o, res_o) = memory(8 << 20);
    let mut h_o = tc_o.factory.candidate_history(&res_o)?;
    let nodes_o = [
        path_sym(0, 1, None, 0),
        path_sym(1, 2, Some(0), 1),
        path_sym(1, 1, Some(0), 1),
        path_sym(2, 1, Some(2), 2),
        path_sym(3, 2, Some(3), 3),
    ];
    let o1 = verdict_step(&mut h_o, &tc_o, &nodes_o, 1, sym_b, 1, 0..4)?;
    let o4 = verdict_step(&mut h_o, &tc_o, &nodes_o, 4, sym_b, 1, 0..4)?;
    transcript.push(format!(
        "opaque BatchFloatSum: B1={o1} B4={o4} inputs={:?}",
        *tc_o.inputs.lock().unwrap()
    ));
    drop(h_o);
    assert_eq!(pool_o.reserved(), 0);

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
    let v1 = verdict_step(&mut h_v, &tc_v, &nodes_v, 1, sym_b, 1, 0..3)?;
    h_v.discard(1);
    nodes_v.pop();
    nodes_v.extend([path_sym(1, 1, Some(0), 1), path_sym(2, 2, Some(1), 2)]);
    let v2 = verdict_step(&mut h_v, &tc_v, &nodes_v, 2, sym_b, 1, 0..3)?;
    transcript.push(format!(
        "volatile SUM(A.price): B1={v1}+discard B2={v2} inputs={:?}",
        *tc_v.inputs.lock().unwrap()
    ));
    drop(h_v);
    assert_eq!(pool_v.reserved(), 0);

    assert_eq!(
        transcript.join("\n"),
        "\
sum_a (accept, n=32): r1(n1)=+2 r2(n3)=+2 -> total=62 replayed=0 bsearch=0 tscan=0; truncate(0) -> tscan=1 gathered=+33 (reject)
sum_a (reject+discard, n=32): r1(n1)=+2 r2(n2)=+2 -> total=62 replayed=0 bsearch=0 tscan=0; truncate(0) -> tscan=1 gathered=+33 (reject)
opaque BatchFloatSum: B1=true B4=true inputs=[[1], [1, 9007199254740992, -9007199254740992]]
volatile SUM(A.price): B1=false+discard B2=true inputs=[[5], [5, 7]]"
    );
    Ok(())
}

#[test]
fn alternating_symbols_and_boundary_replay_transcript() -> Result<()> {
    let n = 32usize;
    let prices: Vec<i64> = (1..=n as i64).collect();
    let (mut sum_a, mut sum_b) = (0i64, 0i64);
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
        let (sym_idx, sym) = if i % 2 == 0 { (1, sym_a) } else { (2, sym_b) };
        nodes.push(path_sym(i, sym_idx, (i as u32).checked_sub(1), i as u32));
        assert!(verdict_step(&mut h, &tc, &nodes, i as u32, sym, 1, 0..n)?);
    }
    assert_eq!(h.gathered_rows(), (2 * n - 1) as u64);
    assert_eq!(h.replayed_rows(), 0);
    assert_eq!(h.trace_visits(), (3 * n - 3) as u64);
    assert_eq!(h.boundary_storage().0, n);
    assert_eq!((h.boundary_searches, h.truncate_scans), (0, 0));
    h.truncate(n / 2);
    assert_eq!((h.boundary_storage().0, h.truncate_scans), (n / 2, 1));
    drop(h);
    assert_eq!(pool.reserved(), 0);

    let f = test_case(
        vec![10, 20, 30, 40, 50, 60, 1, 2, 3, 4],
        vec![10, 30, 0, 0, 0, 210, -1, 0, 0, 39],
        false,
    )?;
    let (pool_b, res_b) = memory(8 << 20);
    let mut hb = f.factory.candidate_history(&res_b)?;
    let nodes_b = [
        path(0, None, 0),
        path(1, Some(0), 1),
        path(2, Some(1), 2),
        path(3, Some(2), 3),
        path(4, Some(3), 4),
        path(5, Some(4), 5),
        path(6, None, 0),
        path(7, Some(1), 2),
        path(8, Some(7), 3),
        path(9, Some(8), 4),
    ];
    let mut transcript = Vec::new();
    for (label, node) in [
        ("n0 root", 0),
        ("n1 live ext", 1),
        ("n5 live ext past 3 local nodes", 5),
        ("n6 rejected root", 6),
        ("n9 fork off n1 with tail [7,8,9]", 9),
    ] {
        let (g0, r0, b0) = (hb.gathered_rows(), hb.replayed_rows(), hb.boundary_searches);
        let ok = verdict(&mut hb, &f, &nodes_b, node, nodes_b.len())?;
        transcript.push(format!(
            "{label} -> {} gathered=+{} replayed=+{} bsearch=+{} boundaries={}",
            if ok { "accept" } else { "reject" },
            hb.gathered_rows() - g0,
            hb.replayed_rows() - r0,
            hb.boundary_searches - b0,
            hb.boundary_storage().0,
        ));
    }
    assert_eq!(
        transcript.join("\n"),
        "\
n0 root -> accept gathered=+1 replayed=+0 bsearch=+0 boundaries=1
n1 live ext -> accept gathered=+1 replayed=+0 bsearch=+0 boundaries=2
n5 live ext past 3 local nodes -> accept gathered=+4 replayed=+0 bsearch=+0 boundaries=3
n6 rejected root -> reject gathered=+1 replayed=+0 bsearch=+0 boundaries=3
n9 fork off n1 with tail [7,8,9] -> accept gathered=+5 replayed=+2 bsearch=+3 boundaries=4"
    );
    drop(hb);
    assert_eq!(pool_b.reserved(), 0);
    Ok(())
}

#[test]
fn many_symbol_history_skips_scans_and_releases_discarded_accumulators() -> Result<()> {
    const ACC_BYTES: usize = 256 << 10;
    let symbol_count = 64usize;
    let udaf = Arc::new(create_udaf(
        "large_buffer_sum",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::new(BatchFloatSum::with_payload(ACC_BYTES)))),
        Arc::new(vec![DataType::Float64]),
    ));
    let (tc, symbols) = aggregate_case(
        vec![10, 10, 20],
        Arc::new(Int64Array::from(vec![-1, 10, 20])),
        false,
        udaf,
        Arc::new(Column::new("s", 0)),
        symbol_count,
    )?;
    // 768 KiB fits at most 2 live 256 KiB accumulators, never 64 leaked ones.
    let (pool, reservation) = memory(768 << 10);
    let mut h = tc.factory.candidate_history(&reservation)?;
    let baseline = pool.reserved();
    let live_accs = |p: &Arc<dyn MemoryPool>| (p.reserved() - baseline) / ACC_BYTES;
    let check = |h: &mut CandidateHistory, nodes: &[PathNode], node, sym_idx, m| {
        verdict_step(h, &tc, nodes, node, symbols[sym_idx], m, 0..3)
    };
    let mut transcript = Vec::new();

    let mut nodes: Vec<PathNode> = (0..symbol_count)
        .map(|i| path_sym(0, i + 1, None, 0))
        .collect();
    for i in 0..symbol_count {
        assert!(!check(&mut h, &nodes, i as u32, i, 1)?);
        assert_eq!(live_accs(&pool), 0);
        h.discard(i as u32);
    }
    transcript.push(format!(
        "64x reject+discard -> live_acc={} tscan={} bsearch={}",
        live_accs(&pool),
        h.truncate_scans,
        h.boundary_searches,
    ));

    let retained = nodes.len() as u32;
    nodes.push(path_sym(1, 1, None, 0));
    assert!(check(&mut h, &nodes, retained, 0, 1)?);
    let after_accept = live_accs(&pool);
    for i in 1..symbol_count {
        let idx = nodes.len() as u32;
        nodes.push(path_sym(0, i + 1, None, 0));
        assert!(!check(&mut h, &nodes, idx, i, 1)?);
        h.discard(idx);
    }
    transcript.push(format!(
        "accept S1@n{retained} + 63x fresh reject+discard -> live_acc={after_accept}->{} tscan={} bsearch={}",
        live_accs(&pool),
        h.truncate_scans,
        h.boundary_searches,
    ));

    let pending = nodes.len() as u32;
    nodes.push(path_sym(1, 2, None, 0));
    h.begin(pending, symbols[1], 1)?;
    while live_accs(&pool) < 2 {
        assert_eq!(
            h.advance(&tc.collection, &nodes, 0, 0, 3, &mut |_| Ok(()))?,
            None
        );
    }
    let peak_pending = live_accs(&pool);
    h.discard(pending);
    transcript.push(format!(
        "pending S2@n{pending} -> discard -> live_acc={peak_pending}->{} tscan={}",
        live_accs(&pool),
        h.truncate_scans,
    ));

    nodes[retained as usize] = path_sym(2, 3, None, 0);
    let g0 = h.gathered_rows();
    assert!(check(&mut h, &nodes, retained, 2, 1)?);
    transcript.push(format!(
        "reuse n{retained} by S3 -> live_acc={} gathered=+{} tscan={}",
        live_accs(&pool),
        h.gathered_rows() - g0,
        h.truncate_scans,
    ));

    h.discard(retained);
    transcript.push(format!(
        "discard retained n{retained} -> live_acc={} tscan={}",
        live_accs(&pool),
        h.truncate_scans,
    ));

    nodes[retained as usize] = path_sym(1, 1, None, 0);
    assert!(check(&mut h, &nodes, retained, 0, 1)?);
    assert_eq!(live_accs(&pool), 1);
    nodes[0] = path_sym(0, 4, None, 0);
    assert!(!check(&mut h, &nodes, 0, 3, 2)?);
    transcript.push(format!(
        "match 1->2 reset via rejected S4@n0 -> live_acc={} tscan={}",
        live_accs(&pool),
        h.truncate_scans,
    ));

    assert_eq!(
        transcript.join("\n"),
        "\
64x reject+discard -> live_acc=0 tscan=0 bsearch=0
accept S1@n64 + 63x fresh reject+discard -> live_acc=1->1 tscan=0 bsearch=0
pending S2@n128 -> discard -> live_acc=2->1 tscan=0
reuse n64 by S3 -> live_acc=1 gathered=+1 tscan=1
discard retained n64 -> live_acc=0 tscan=2
match 1->2 reset via rejected S4@n0 -> live_acc=0 tscan=3"
    );
    drop(h);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}
