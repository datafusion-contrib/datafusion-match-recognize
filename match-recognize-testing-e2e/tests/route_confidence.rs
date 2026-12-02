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

use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, Float32Array, Float64Array,
    Int32Array, StringArray, UInt64Array,
};
use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::prelude::SessionContext;
use datafusion_match_recognize::MatchRecognizeConfig;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "route_confidence/anchor_preparation.rs"]
mod anchor_preparation;
#[path = "route_confidence/computed_input_preparation.rs"]
mod computed_input_preparation;
#[path = "support/confidence.rs"]
mod confidence;
#[path = "route_confidence/decimal_float_and_matrix.rs"]
mod decimal_float_and_matrix;
#[path = "route_confidence/direct_predicate.rs"]
mod direct_predicate;
#[path = "route_confidence/exact_domains_and_history.rs"]
mod exact_domains_and_history;
#[path = "route_confidence/guards_and_aggregates.rs"]
mod guards_and_aggregates;
#[path = "route_confidence/navigation_and_fallible_guards.rs"]
mod navigation_and_fallible_guards;
#[path = "route_confidence/predicate_and_register_routes.rs"]
mod predicate_and_register_routes;

use confidence::{
    AGGREGATE_ALL_ROWS, AGGREGATE_NONEMPTY_ROWS, AGGREGATE_ONE_TWO_B_ROWS,
    AGGREGATE_OPTIONAL_ROWS, AGGREGATE_PAIR_ROWS, AGGREGATE_SINGLE_B_ROWS,
    ConfidenceContextBuilder, ConfidenceTableSetup, TestResult, aggregate_matrix_context,
    aggregate_matrix_query as render_aggregate_matrix_query, assert_plan_fragments,
    evaluator_read_counts, explain_text, match_recognize_line, matcher_metric,
    run_query_lines, run_query_lines_sorted, run_query_with_plan, run_statement,
    sorted_rows,
};

const CREATE_ROUTE_TABLE: &str = "
CREATE TABLE route_confidence_events (
    part INT,
    ord INT,
    phase VARCHAR,
    qty INT,
    price INT,
    flag BOOLEAN
)";

const INSERT_ROUTE_EVENTS: &str = "
INSERT INTO route_confidence_events VALUES
    (1, 1, 'A', 1, 100, true),
    (1, 2, 'B', 2, 105, true),
    (1, 3, 'B', 3, 110, false),
    (1, 4, 'C', 1, 120, true),
    (1, 5, 'A', 1, 130, false),
    (1, 6, 'B', 4, 135, true),
    (1, 7, 'C', 1, 140, true),
    (2, 1, 'A', 1, 200, true),
    (2, 2, 'B', 5, 205, false),
    (2, 3, 'C', 1, 210, true),
    (2, 4, 'A', 1, 215, true),
    (2, 5, 'B', 6, 220, true),
    (2, 6, 'B', 7, 225, true),
    (2, 7, 'C', 1, 230, true)
";

const CREATE_DECIMAL_ROUTE_TABLE: &str = "
CREATE TABLE vm_decimal_route_events (
    part INT,
    ord INT,
    phase VARCHAR,
    x DECIMAL(15, 2),
    y DECIMAL(15, 2),
    z DECIMAL(50, 2)
)";

const INSERT_DECIMAL_ROUTE_EVENTS: &str = "
INSERT INTO vm_decimal_route_events VALUES
    (1, 1, 'B', 1.00, 2.00, 1.00),
    (1, 2, 'B', 2.00, 4.00, 2.00),
    (1, 3, 'B', 3.00, 6.00, 3.00),
    (1, 4, 'C', 0.00, 0.00, 0.00),
    (2, 1, 'A', 4.00, 0.00, 8.00),
    (2, 2, 'A', 5.00, 0.00, 12.00),
    (2, 3, 'B', 0.00, 0.00, 0.00),
    (3, 1, 'A', 5.00, 0.00, 5.00),
    (3, 2, 'B', 4.00, 0.00, 4.00),
    (3, 3, 'B', 6.00, 0.00, 6.00),
    (3, 4, 'C', 0.00, 0.00, 0.00),
    (4, 1, 'F', 10.55, 0.00, 20.65),
    (4, 2, 'F', 10.75, 0.00, 20.85),
    (5, 1, 'S', 40.00, 0.00, 40.00),
    (5, 2, 'U', 35.00, 0.00, 35.00),
    (5, 3, 'U', 31.00, 0.00, 31.00),
    (5, 4, 'D', 29.00, 0.00, 29.00)
";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RouteConfig {
    Default,
    NoManagedAggregates,
    NoVmAgg,
    NoStaticExtraction,
}

#[derive(Clone, Copy)]
struct RouteCase {
    name: &'static str,
    define_b: &'static str,
    expected_plan_fragments: &'static [&'static str],
    expected_guard_rows: &'static [&'static str],
}

#[derive(Clone, Copy)]
struct ExecutionVariant {
    name: &'static str,
    batch_size: usize,
    target_partitions: usize,
    config: RouteConfig,
}

const INCREMENTAL_VM_DEFINE: &str = "phase = 'B' AND COUNT(B.price) >= 1";

fn route_cases() -> &'static [RouteCase] {
    &[
        RouteCase {
            name: "static_phase_route",
            define_b: "phase = 'B'",
            expected_plan_fragments: &["MatchRecognizePatternExec", "B: Static"],
            expected_guard_rows: &["3 1 1 2 3 1 2", "3 2 4 5 6 1 0"],
        },
        RouteCase {
            name: "incremental_count_vm_route",
            // A nullable value keeps COUNT(B.price) in the register-backed route.
            define_b: INCREMENTAL_VM_DEFINE,
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental{vm:direct-expr}",
                "__mr_managed_agg_0=count(route_confidence_events.price)@B:Registers",
                "register_writers=[B[Inc r0 if value[0] is valid",
            ],
            expected_guard_rows: &["3 1 4 5 6 1 0"],
        },
        RouteCase {
            name: "incremental_sum_register_route",
            define_b: "phase = 'B' AND SUM(B.qty) >= 1",
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental{vm:direct-expr}",
                "__mr_managed_agg_0=sum(CAST(route_confidence_events.qty AS Int64))@B:Registers[Compact]",
                "SUM(B.qty):DirectRegister",
                "register_writers=[B[Add r0 <- value[0], count r1 if value[0] is valid",
            ],
            expected_guard_rows: &["3 1 1 2 3 1 2"],
        },
        RouteCase {
            name: "incremental_multiple_registers_route",
            define_b: "phase = 'B' AND COUNT(B.price) >= 1 AND SUM(B.qty) >= 1",
            expected_plan_fragments: &[
                "MatchRecognizePatternExec",
                "B: Incremental{vm:direct-expr}",
                "count(route_confidence_events.price)@B:Registers",
                "sum(CAST(route_confidence_events.qty AS Int64))@B:Registers",
            ],
            expected_guard_rows: &[],
        },
    ]
}

fn execution_variants() -> &'static [ExecutionVariant] {
    &[
        ExecutionVariant {
            name: "batch_8192_partitions_4_default",
            batch_size: 8192,
            target_partitions: 4,
            config: RouteConfig::Default,
        },
        ExecutionVariant {
            name: "batch_1_partitions_1_default",
            batch_size: 1,
            target_partitions: 1,
            config: RouteConfig::Default,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_default",
            batch_size: 2,
            target_partitions: 4,
            config: RouteConfig::Default,
        },
        ExecutionVariant {
            name: "batch_3_partitions_2_no_static_extraction",
            batch_size: 3,
            target_partitions: 2,
            config: RouteConfig::NoStaticExtraction,
        },
        ExecutionVariant {
            name: "batch_2_partitions_4_no_vmagg",
            batch_size: 2,
            target_partitions: 4,
            config: RouteConfig::NoVmAgg,
        },
        ExecutionVariant {
            name: "batch_2_partitions_1_no_managed_aggregates",
            batch_size: 2,
            target_partitions: 1,
            config: RouteConfig::NoManagedAggregates,
        },
    ]
}

fn expected_route_rows() -> &'static [&'static str] {
    &[
        "1 1 1 2 4 2 5",
        "1 2 5 6 7 1 4",
        "2 1 1 2 3 1 5",
        "2 2 4 5 7 2 13",
    ]
}

fn route_query(define_b: &str) -> String {
    format!(
        "
SELECT part, match_no, start_ord, first_b_ord, end_ord, b_rows, b_qty
FROM route_confidence_events
MATCH_RECOGNIZE (
    PARTITION BY part
    ORDER BY ord
    MEASURES
        MATCH_NUMBER() AS match_no,
        FIRST(A.ord) AS start_ord,
        FIRST(B.ord) AS first_b_ord,
        FIRST(C.ord) AS end_ord,
        COUNT(B.*) AS b_rows,
        CAST(COALESCE(SUM(B.qty), 0) AS BIGINT) AS b_qty
    ONE ROW PER MATCH
    PATTERN (A B+ C)
    DEFINE
        A AS phase = 'A',
        B AS {define_b},
        C AS phase = 'C'
)
ORDER BY part, match_no"
    )
}

async fn setup_exact_domain_context(
    route_config: RouteConfig,
) -> TestResult<SessionContext> {
    let ctx = ConfidenceContextBuilder::new(8, 1, route_config.match_recognize_config())
        .build()
        .await?;
    ctx.register_batch("vm_exact_uint64_events", exact_uint64_batch()?)?;
    ctx.register_batch("vm_exact_float32_extrema", exact_float32_extrema_batch()?)?;
    ctx.register_batch(
        "vm_exact_float32_navigation",
        exact_float32_navigation_batch()?,
    )?;
    Ok(ctx)
}

async fn setup_decimal_route_context(
    route_config: RouteConfig,
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(8, 1, route_config.match_recognize_config())
        .with_table(ConfidenceTableSetup::new(
            "decimal route",
            CREATE_DECIMAL_ROUTE_TABLE,
            INSERT_DECIMAL_ROUTE_EVENTS,
        ))
        .build()
        .await
}

async fn setup_nullable_static_shortcut_context(
    route_config: RouteConfig,
) -> TestResult<SessionContext> {
    let ctx = ConfidenceContextBuilder::new(2, 1, route_config.match_recognize_config())
        .build()
        .await?;
    ctx.register_batch(
        "nullable_static_shortcut_events",
        nullable_static_shortcut_batch()?,
    )?;
    Ok(ctx)
}

fn nullable_static_shortcut_batch() -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ord", DataType::Int32, false),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let flag = BooleanArray::new(
        BooleanBuffer::from(vec![true, true, false]),
        Some(NullBuffer::from(vec![false, true, true])),
    );
    assert!(
        flag.value(0),
        "test_case must retain a true bit beneath null"
    );
    assert!(!flag.is_valid(0), "test_case first row must be null");

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            Arc::new(flag) as ArrayRef,
        ],
    )?)
}

fn exact_history_batch() -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("value", DataType::UInt64, false),
        Field::new("flag", DataType::Boolean, false),
    ]));
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1; 5])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
            Arc::new(StringArray::from(vec!["Q", "Q", "Q", "D", "C"])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![1, 2, 4, 0, 0])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![true, true, true, false, false]))
                as ArrayRef,
        ],
    )?)
}

fn exact_uint64_batch() -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("value", DataType::UInt64, false),
    ]));
    let high = i64::MAX as u64 + 1;
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1, 1, 1, 1, 2, 2, 2, 2])),
        Arc::new(Int32Array::from(vec![1, 2, 3, 4, 1, 2, 3, 4])),
        Arc::new(StringArray::from(vec![
            "A", "B", "B", "C", "A", "B", "B", "C",
        ])),
        Arc::new(UInt64Array::from(vec![
            0,
            u64::MAX,
            high,
            0,
            0,
            u64::MAX,
            2,
            0,
        ])),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

fn exact_float32_extrema_batch() -> TestResult<RecordBatch> {
    exact_float32_batch(&[
        0.0,
        0.0,
        -0.0,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0x7fc0_0002),
        0.0,
    ])
}

fn exact_float32_navigation_batch() -> TestResult<RecordBatch> {
    exact_float32_batch(&[0.0, 0.0, -0.0, 0.0])
}

fn exact_float32_batch(values: &[f32]) -> TestResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("part", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("value", DataType::Float32, false),
    ]));
    let phases = match values.len() {
        6 => vec!["A", "B", "B", "B", "B", "C"],
        4 => vec!["A", "B", "B", "C"],
        len => panic!("unsupported exact Float32 test_case length {len}"),
    };
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1; values.len()])),
        Arc::new(Int32Array::from_iter_values(1..=values.len() as i32)),
        Arc::new(StringArray::from(phases)),
        Arc::new(Float32Array::from(values.to_vec())),
    ];
    Ok(RecordBatch::try_new(schema, columns)?)
}

fn single_float32_bits(batches: &[RecordBatch], column: usize) -> u32 {
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        1,
        "exact Float32 query should return exactly one row"
    );
    let batch = batches
        .iter()
        .find(|batch| batch.num_rows() == 1)
        .expect("one non-empty result batch");
    let values = batch
        .column(column)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("exact Float32 result column");
    assert_eq!(values.null_count(), 0, "unexpected NULL in output {column}");
    values.value(0).to_bits()
}

async fn setup_context(
    batch_size: usize,
    target_partitions: usize,
    route_config: RouteConfig,
) -> TestResult<SessionContext> {
    ConfidenceContextBuilder::new(
        batch_size,
        target_partitions,
        route_config.match_recognize_config(),
    )
    .with_table(ConfidenceTableSetup::new(
        "route confidence",
        CREATE_ROUTE_TABLE,
        INSERT_ROUTE_EVENTS,
    ))
    .build()
    .await
}

impl RouteConfig {
    fn match_recognize_config(self) -> MatchRecognizeConfig {
        let mut config = MatchRecognizeConfig::default();
        match self {
            Self::Default => {}
            Self::NoManagedAggregates => {
                config.diagnostics.disable_managed_aggregates = true
            }
            Self::NoVmAgg => config.diagnostics.disable_register_aggregate_backend = true,
            Self::NoStaticExtraction => {
                config.diagnostics.disable_static_extraction = true
            }
        }
        config
    }
}
