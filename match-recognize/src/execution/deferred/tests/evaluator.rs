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

fn aggregate_case(
    prices: Vec<i64>,
    expected: ArrayRef,
    volatile: bool,
    function: Arc<AggregateUDF>,
    lhs: Arc<dyn PhysicalExpr>,
    symbol_count: usize,
    filter_sym_a: bool,
) -> Result<(TestHarness, Vec<SymbolId>)> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("price", DataType::Int64, false),
        Field::new("expected", expected.data_type().clone(), false),
    ]));
    let mut history_fields = vec![
        schema.field(0).clone(),
        schema.field(1).clone(),
        MatchMetadataColumn::PathId.arrow_field().as_ref().clone(),
    ];
    if filter_sym_a {
        history_fields.push(Field::new("is_a", DataType::Boolean, true));
    }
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
        filter: filter_sym_a
            .then(|| Arc::new(Column::new("is_a", 3)) as Arc<dyn PhysicalExpr>),
        order_bys: Vec::new(),
    });
    let mut expressions = vec![None];
    let mut names = vec![None];
    let mut symbols = Vec::with_capacity(symbol_count);
    for idx in 1..=symbol_count {
        expressions.push((!filter_sym_a || idx > 1).then(|| Arc::clone(&predicate)));
        names.push(Some(if symbol_count == 1 {
            "A".to_owned()
        } else {
            format!("S{idx}")
        }));
        symbols.push(SymbolId::try_new(idx, symbol_count + 1).unwrap());
    }
    let mut sources = vec![
        HistorySource::Input(0),
        HistorySource::Input(1),
        HistorySource::Encoded(DeferredMetadataColumnOwner::Metadata(
            MatchMetadataColumn::PathId,
        )),
    ];
    if filter_sym_a {
        sources.push(HistorySource::Encoded(
            DeferredMetadataColumnOwner::Classifier(symbols[0]),
        ));
    }
    let factory = DeferredEvaluatorFactory::try_new(
        DeferredSchemaColumnPlan::try_new_history(history, sources)?,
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
    Ok(aggregate_case(prices, expected, volatile, function, lhs, 1, false)?.0)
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
    for node in [0, 2, 3] {
        assert!(verdict(&mut history, &f, &nodes, node, 5)?, "node {node}");
    }
    assert_eq!(history.boundary_searches, 0);
    assert!(verdict(&mut history, &f, &nodes, 4, 5)?);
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
    assert_eq!((history.gathered_rows(), history.boundary_searches), (8, 3));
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

#[test]
fn excluded_sibling_reuse_exact_grouping_and_alternating_history() -> Result<()> {
    let n = 32usize;
    let prices: Vec<i64> = (1..=n as i64).collect();
    let sum_col = || Arc::new(Column::new("s", 0)) as Arc<dyn PhysicalExpr>;
    let sum_fn = datafusion::functions_aggregate::sum::sum_udaf;
    let (pool, res) = memory(8 << 20);

    // D1: grouping-invariant SUM(A.price) reuses its A parent across accepting and
    // rejected+discarded B siblings, with zero boundary searches or truncate scans.
    let expected_accept: Vec<i64> =
        (0..n).map(|k| prices[..k].iter().sum::<i64>()).collect();
    for (accepting, expected) in [(true, expected_accept), (false, vec![-1; n])] {
        let (tc, syms) = aggregate_case(
            prices.clone(),
            Arc::new(Int64Array::from(expected)),
            false,
            sum_fn(),
            sum_col(),
            2,
            true,
        )?;
        let mut h = tc.factory.candidate_history(&res)?;
        let mut nodes = vec![path_sym(0, 1, None, 0)];
        let mut last_a = 0u32;
        for row in 1..n {
            let b_idx = nodes.len() as u32;
            nodes.push(path_sym(row, 2, Some(last_a), row as u32));
            assert_eq!(
                verdict_step(&mut h, &tc, &nodes, b_idx, syms[1], 1, 0..n)?,
                accepting
            );
            if !accepting {
                h.discard(b_idx);
                nodes.pop();
            }
            let prev_a = last_a;
            last_a = nodes.len() as u32;
            nodes.push(path_sym(row, 1, Some(prev_a), row as u32));
        }
        assert_eq!(
            (
                h.gathered_rows(),
                h.trace_visits(),
                h.boundary_searches,
                h.truncate_scans
            ),
            ((2 * (n - 1)) as u64, (3 * (n - 1) - 1) as u64, 0, 0)
        );
        let before = h.gathered_rows();
        h.truncate(0);
        nodes.push(path_sym(n - 1, 2, Some(last_a), n as u32));
        let _ = verdict_step(
            &mut h,
            &tc,
            &nodes,
            nodes.len() as u32 - 1,
            syms[1],
            1,
            0..n,
        )?;
        assert_eq!(
            (h.truncate_scans, h.gathered_rows() - before),
            (1, (n + 1) as u64)
        );
        drop(h);
        assert_eq!(pool.reserved(), 0);
    }

    // Opaque UDAF and volatile aggregate share one 3-ancestor sibling path: neither
    // may promote A0 to a boundary or cache rejected B1's delta under A0.
    let opaque = Arc::new(create_udaf(
        "batch_float_sum_sibling",
        vec![DataType::Int64],
        Arc::new(DataType::Int64),
        Volatility::Immutable,
        Arc::new(|_| Ok(Box::new(BatchFloatSum::default()))),
        Arc::new(vec![DataType::Float64]),
    ));
    let large = 1_i64 << 53;
    let sibling_nodes = [
        path_sym(0, 1, None, 0),
        path_sym(1, 2, Some(0), 1),
        path_sym(1, 1, Some(0), 1),
        path_sym(2, 1, Some(2), 2),
        path_sym(3, 2, Some(3), 3),
    ];
    let mut transcript = Vec::new();
    for (label, ps, exp, volatile, udaf) in [
        (
            "opaque BatchFloatSum",
            vec![1, large, -large, 0],
            vec![0, 1, 0, 0],
            false,
            opaque,
        ),
        (
            "volatile SUM(A.price)",
            vec![5, 7, 11, 0],
            vec![0, -1, 0, 23],
            true,
            sum_fn(),
        ),
    ] {
        let (tc, syms) = aggregate_case(
            ps,
            Arc::new(Int64Array::from(exp)),
            volatile,
            udaf,
            sum_col(),
            2,
            true,
        )?;
        let mut h = tc.factory.candidate_history(&res)?;
        let b1 = verdict_step(&mut h, &tc, &sibling_nodes, 1, syms[1], 1, 0..4)?;
        if !b1 {
            h.discard(1);
        }
        let b4 = verdict_step(&mut h, &tc, &sibling_nodes, 4, syms[1], 1, 0..4)?;
        transcript.push(format!(
            "{label}: B1={b1} B4={b4} inputs={:?}",
            *tc.inputs.lock().unwrap()
        ));
        drop(h);
        assert_eq!(pool.reserved(), 0);
    }
    assert_eq!(
        transcript.join("\n"),
        "\
opaque BatchFloatSum: B1=true B4=true inputs=[[1], [1, 9007199254740992, -9007199254740992]]
volatile SUM(A.price): B1=false B4=true inputs=[[5], [5, 7, 11]]"
    );

    // D2: alternating two deferred symbols retain per-symbol live state.
    let prefix_sums: Vec<i64> = (1..=n as i64).map(|k| k * (k + 1) / 2).collect();
    let (tc, syms) = aggregate_case(
        prices,
        Arc::new(Int64Array::from(prefix_sums)),
        false,
        sum_fn(),
        sum_col(),
        2,
        false,
    )?;
    let mut h = tc.factory.candidate_history(&res)?;
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        nodes.push(path_sym(
            i,
            (i % 2) + 1,
            (i as u32).checked_sub(1),
            i as u32,
        ));
        assert!(verdict_step(
            &mut h,
            &tc,
            &nodes,
            i as u32,
            syms[i % 2],
            1,
            0..n
        )?);
    }
    assert_eq!(
        (
            h.gathered_rows(),
            h.trace_visits(),
            h.boundary_storage().0,
            h.boundary_searches,
            h.truncate_scans
        ),
        ((2 * n - 1) as u64, (3 * n - 3) as u64, n, 0, 0)
    );
    h.truncate(n / 2);
    assert_eq!((h.boundary_storage().0, h.truncate_scans), (n / 2, 1));
    drop(h);
    assert_eq!(pool.reserved(), 0);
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
        false,
    )?;
    // 768 KiB fits at most 2 live 256 KiB accumulators, never 64 leaked ones.
    let (pool, reservation) = memory(768 << 10);
    let mut h = tc.factory.candidate_history(&reservation)?;
    let baseline = pool.reserved();
    let live_accs = |p: &Arc<dyn MemoryPool>| (p.reserved() - baseline) / ACC_BYTES;
    let check = |h: &mut CandidateHistory, nodes: &[PathNode], node, sym_idx, m| {
        verdict_step(h, &tc, nodes, node, symbols[sym_idx], m, 0..3)
    };
    let mut nodes: Vec<PathNode> = (0..symbol_count)
        .map(|i| path_sym(0, i + 1, None, 0))
        .collect();
    for i in 0..symbol_count {
        assert!(!check(&mut h, &nodes, i as u32, i, 1)?);
        assert_eq!(live_accs(&pool), 0);
        h.discard(i as u32);
    }
    assert_eq!((h.truncate_scans, h.boundary_searches), (0, 0));

    let retained = nodes.len() as u32;
    nodes.push(path_sym(1, 1, None, 0));
    assert!(check(&mut h, &nodes, retained, 0, 1)?);
    assert_eq!(live_accs(&pool), 1);
    for i in 1..symbol_count {
        let idx = nodes.len() as u32;
        nodes.push(path_sym(0, i + 1, None, 0));
        assert!(!check(&mut h, &nodes, idx, i, 1)?);
        h.discard(idx);
    }
    assert_eq!(
        (live_accs(&pool), h.truncate_scans, h.boundary_searches),
        (1, 0, 0)
    );

    // Pending invalidation above retained_end frees S2 without scanning all 64 symbols.
    let pending = nodes.len() as u32;
    nodes.push(path_sym(1, 2, None, 0));
    h.begin(pending, symbols[1], 1)?;
    while live_accs(&pool) < 2 {
        assert_eq!(
            h.advance(&tc.collection, &nodes, 0, 0, 3, &mut |_| Ok(()))?,
            None
        );
    }
    h.discard(pending);
    assert_eq!((live_accs(&pool), h.truncate_scans), (1, 0));

    // Arena reuse, explicit discard, and match-number reset each truncate & release memory.
    nodes[retained as usize] = path_sym(2, 3, None, 0);
    assert!(check(&mut h, &nodes, retained, 2, 1)?);
    assert_eq!((live_accs(&pool), h.truncate_scans), (1, 1));
    h.discard(retained);
    assert_eq!((live_accs(&pool), h.truncate_scans), (0, 2));
    nodes[retained as usize] = path_sym(1, 1, None, 0);
    assert!(check(&mut h, &nodes, retained, 0, 1)?);
    nodes[0] = path_sym(0, 4, None, 0);
    assert!(!check(&mut h, &nodes, 0, 3, 2)?);
    assert_eq!((live_accs(&pool), h.truncate_scans), (0, 3));
    drop(h);
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[test]
fn deferred_zero_offset_navigation_filters_non_anchor_rows_and_preserves_nonzero_shift()
-> Result<()> {
    use crate::core::{
        AfterMatchSkip, MatchRecognizeOutputSpec, Pattern, RowsPerMatch, Symbol,
        classifier_bits_col_name,
    };
    use crate::functions::udaf::{mr_next_udaf, mr_prev_udaf};
    use crate::planning::logical::{
        ExecutableMatchProgramInput, LogicalMatchOutput, LogicalMatchProgramInput,
        LogicalSymbolInput, MatchRecognize,
    };
    use crate::planning::{
        MatchCompilerOptions, SymbolRelationships, compile_match_program,
    };
    use datafusion::common::DFSchema;
    use datafusion::logical_expr::expr::{WindowFunction, WindowFunctionDefinition};
    use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion::logical_expr::{EmptyRelation, Expr, LogicalPlan, col, lit};
    use datafusion::physical_planner::DefaultPhysicalPlanner;
    use datafusion::prelude::SessionContext;

    let x = col("x");
    let div = lit(10_i64) / x.clone();
    let mask_a = col(classifier_bits_col_name("A"));
    let seen = Arc::new(Mutex::new(Vec::<i64>::new()));
    let observed = Arc::clone(&seen);
    let probe = create_udf(
        "probe_anchor_x",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args: &[ColumnarValue]| {
            let ColumnarValue::Array(array) = &args[0] else {
                unreachable!("expected x array");
            };
            let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
            observed.lock().unwrap().extend_from_slice(values.values());
            Ok(args[0].clone())
        }),
    )
    .call(vec![x.clone()]);
    let nav = |udaf: Arc<AggregateUDF>, args: Vec<Expr>| {
        Expr::WindowFunction(Box::new(WindowFunction::new(
            WindowFunctionDefinition::AggregateUDF(udaf),
            args,
        )))
    };

    let pred_b = nav(
        mr_prev_udaf(),
        vec![
            div.clone(),
            lit(0_u64),
            lit(ScalarValue::Null),
            mask_a.clone(),
        ],
    )
    .gt(lit(0_i64));
    let pred_c = nav(
        mr_next_udaf(),
        vec![div.clone(), lit(0_i64), lit(-1_i64), mask_a.clone()],
    )
    .lt(lit(0_i64));
    let pred_d = nav(
        mr_prev_udaf(),
        vec![
            div,
            lit(0_u64),
            lit(-1_i64),
            mask_a.clone(),
            lit(true),
            lit(0_u64),
        ],
    )
    .eq(lit(5_i64));
    let pred_e = nav(
        mr_prev_udaf(),
        vec![x, lit(1_u64), lit(-1_i64), mask_a.clone()],
    )
    .eq(lit(10_i64));
    let pred_f = nav(
        mr_prev_udaf(),
        vec![probe, lit(0_u64), lit(ScalarValue::Null), mask_a],
    )
    .eq(lit(10_i64));

    let build = |sym_names: &[&str],
                 defs: Vec<LogicalSymbolInput>|
     -> Result<DeferredEvaluatorFactory> {
        let field = Field::new("x", DataType::Int64, false);
        let df_schema = Arc::new(DFSchema::try_from(Schema::new(vec![field.clone()]))?);
        let input = LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: Arc::clone(&df_schema),
        });
        let pattern = Pattern::Concat(
            sym_names
                .iter()
                .map(|&name| Pattern::Symbol(Symbol::Named(name.into())))
                .collect(),
        );
        let node = MatchRecognize::try_new(
            input,
            LogicalMatchProgramInput {
                partition_by: vec![],
                order_by: vec![],
                after_skip: AfterMatchSkip::PastLastRow,
                pattern,
                symbols: defs,
                match_aware: ExecutableMatchProgramInput::new(vec![], vec![]),
                output: LogicalMatchOutput::rows(
                    RowsPerMatch::OneRow,
                    MatchRecognizeOutputSpec::new(vec![], vec![], vec![]),
                ),
                symbol_relationships: SymbolRelationships::default(),
            },
        )?;
        let routed = compile_match_program(
            node.program(),
            df_schema.as_ref(),
            MatchCompilerOptions::default(),
        )?;
        let spec = routed.deferred().expect("deferred program");
        let schema = Arc::new(Schema::new(vec![field]));
        let total = sym_names.len() + 1;
        let symbols: Vec<_> = (1..total)
            .map(|i| SymbolId::try_new(i, total).unwrap())
            .collect();
        let names: Vec<_> = std::iter::once(None)
            .chain(sym_names.iter().map(|&n| Some(n.to_owned())))
            .collect();
        DeferredEvaluatorFactory::try_from_spec(
            spec,
            &DefaultPhysicalPlanner::default(),
            &SessionContext::new().state(),
            &PhysicalPlanningContext::default(),
            &schema,
            &symbols,
            &names,
        )
    };

    let halo_free = build(
        &["A", "B", "C", "D", "F"],
        vec![
            LogicalSymbolInput::deferred("A", lit(true)),
            LogicalSymbolInput::deferred("B", pred_b.clone()),
            LogicalSymbolInput::deferred("C", pred_c),
            LogicalSymbolInput::deferred("D", pred_d),
            LogicalSymbolInput::deferred("F", pred_f),
        ],
    )?;
    let with_halo = build(
        &["A", "B", "C", "E"],
        vec![
            LogicalSymbolInput::deferred("A", lit(true)),
            LogicalSymbolInput::deferred("B", pred_b),
            LogicalSymbolInput::deferred("C", lit(true)),
            LogicalSymbolInput::deferred("E", pred_e),
        ],
    )?;
    // Filtered offset-0 PREV/NEXT are not built-in grouping-invariant aggregates.
    assert!(
        halo_free
            .program
            .operations
            .iter()
            .chain(&with_halo.program.operations)
            .all(|op| !op.grouping_invariant)
    );

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let coll = BatchCollection::try_new(
        vec![RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![2, 10, 0, 10, 20, 0]))],
        )?],
        schema,
    )?;
    let eval = |factory: &DeferredEvaluatorFactory, nodes: &[PathNode]| -> Result<bool> {
        let (pool, res) = memory(8 << 20);
        let mut h = factory.candidate_history(&res)?;
        let node = (nodes.len() - 1) as u32;
        let total = factory.program.predicates.len();
        let sym =
            SymbolId::try_new(nodes[node as usize].step.sym.to_index(), total).unwrap();
        h.begin(node, sym, 1)?;
        let accepted = loop {
            if let Some(accepted) = h.advance(&coll, nodes, 0, 0, 6, &mut |_| Ok(()))? {
                break accepted;
            }
        };
        drop(h);
        assert_eq!(pool.reserved(), 0);
        Ok(accepted)
    };

    // Halo-free offset-0 PREV/NEXT (4-arg, 6-arg compound, volatile) skip non-anchor rows.
    assert!(eval(
        &halo_free,
        &[path_sym(1, 1, None, 0), path_sym(2, 2, Some(0), 1)]
    )?);
    assert!(eval(&halo_free, &[path_sym(2, 3, None, 0)])?);
    assert!(!eval(
        &halo_free,
        &[path_sym(1, 1, None, 0), path_sym(2, 3, Some(0), 1)]
    )?);
    assert!(eval(
        &halo_free,
        &[
            path_sym(0, 1, None, 0),
            path_sym(1, 1, Some(0), 1),
            path_sym(2, 4, Some(1), 2),
        ]
    )?);
    assert!(!eval(
        &halo_free,
        &[path_sym(1, 1, None, 0), path_sym(2, 4, Some(0), 1)]
    )?);
    assert!(eval(
        &halo_free,
        &[path_sym(1, 1, None, 0), path_sym(2, 5, Some(0), 1)]
    )?);
    assert!(!eval(&halo_free, &[path_sym(2, 5, None, 0)])?);
    assert_eq!(*seen.lock().unwrap(), vec![10]);

    // Halo-protected offset-0 PREV still skips non-anchor rows, while non-zero
    // PREV(A.x, 1) still observes non-anchor and pre-match physical neighbors.
    assert!(eval(
        &with_halo,
        &[path_sym(1, 1, None, 0), path_sym(2, 2, Some(0), 1)]
    )?);
    assert!(eval(
        &with_halo,
        &[
            path_sym(3, 3, None, 0),
            path_sym(4, 1, Some(0), 1),
            path_sym(5, 4, Some(1), 2),
        ]
    )?);
    assert!(eval(
        &with_halo,
        &[path_sym(4, 1, None, 0), path_sym(5, 4, Some(0), 1)]
    )?);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn sql_deferred_zero_offset_navigation_filters_anchor_rows() -> Result<()> {
    use datafusion::execution::SessionStateBuilder;

    let ctx = crate::new_match_recognize_context(
        SessionStateBuilder::new().with_default_features(),
    )?;
    for (values, pattern, define, expected) in [
        (
            "(1, 10), (2, 0)",
            "A B",
            "A AS x > 0, B AS PREV(10 / A.x, 0) > 0",
            vec![(1_i64, "A"), (2, "B")],
        ),
        (
            "(1, 0)",
            "A? B",
            "A AS x > 0, B AS PREV(10 / A.x, 0, -1) < 0",
            vec![(1, "B")],
        ),
        (
            "(1, 10), (2, 0)",
            "A B",
            "A AS x > 0, B AS NEXT(10 / A.x, 0) > 0",
            vec![(1, "A"), (2, "B")],
        ),
        (
            "(1, 0)",
            "A? B",
            "A AS x > 0, B AS NEXT(10 / A.x, 0, -1) < 0",
            vec![(1, "B")],
        ),
        (
            "(1, 2), (2, 10), (3, 0)",
            "A A B",
            "A AS x > 0, B AS PREV(FIRST(10 / A.x, 0), 0, -1) = 5",
            vec![(1, "A"), (2, "A"), (3, "B")],
        ),
        (
            "(1, 0)",
            "A? B",
            "A AS x > 0, B AS PREV(FIRST(10 / A.x, 0), 0, -1) < 0",
            vec![(1, "B")],
        ),
        (
            "(1, 10), (2, 0), (3, 0)",
            "A B",
            "A AS x > 0, B AS PREV(10 / A.x, 0) > 0 AND NEXT(B.x + MATCH_NUMBER(), 1) = 1",
            vec![(1, "A"), (2, "B")],
        ),
        (
            "(1, 10), (2, 20), (3, 30)",
            "C A B",
            "C AS x = 10, A AS x = 20, B AS PREV(A.x, 1) = 10",
            vec![(1, "C"), (2, "A"), (3, "B")],
        ),
        (
            "(1, 10), (2, 20), (3, 30)",
            "C A B",
            "C AS x = 10, A AS x = 20, B AS PREV(A.x + MATCH_NUMBER(), 1) = 11",
            vec![(1, "C"), (2, "A"), (3, "B")],
        ),
    ] {
        let sql = format!(
            "WITH t(ord, x) AS (VALUES {values}) \
             SELECT ord, cls FROM t \
             MATCH_RECOGNIZE ( \
                 ORDER BY ord \
                 MEASURES CLASSIFIER() AS cls \
                 ALL ROWS PER MATCH \
                 PATTERN ({pattern}) \
                 DEFINE {define} \
             ) \
             ORDER BY ord"
        );
        let batches = ctx.sql(&sql).await?.collect().await?;
        let mut actual = Vec::new();
        for batch in batches {
            let ords = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let cls = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for row in 0..batch.num_rows() {
                actual.push((ords.value(row), cls.value(row).to_owned()));
            }
        }
        let expected: Vec<(i64, String)> = expected
            .into_iter()
            .map(|(ord, sym)| (ord, sym.to_owned()))
            .collect();
        assert_eq!(actual, expected, "{sql}");
    }

    // Divide-by-zero on an actual anchor row must still raise an execution error.
    let anchor_err = ctx
        .sql(
            "WITH t(ord, x) AS (VALUES (1, 0), (2, 10)) \
             SELECT ord FROM t \
             MATCH_RECOGNIZE ( \
                 ORDER BY ord \
                 ALL ROWS PER MATCH \
                 PATTERN (A B) \
                 DEFINE A AS x >= 0, B AS PREV(10 / A.x, 0) > 0 \
             ) \
             ORDER BY ord",
        )
        .await?
        .collect()
        .await
        .expect_err("divide by zero on an actual anchor row must still fail");
    assert!(
        anchor_err
            .to_string()
            .to_ascii_lowercase()
            .contains("divide by zero"),
        "{anchor_err}"
    );
    Ok(())
}
