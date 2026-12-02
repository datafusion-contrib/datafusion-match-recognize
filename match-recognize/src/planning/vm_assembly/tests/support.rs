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

use std::sync::Arc;

use crate::planning::ManagedAggregate;
use crate::planning::expressions::test_support::SameNameCustomAggregate;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{DFSchema, ScalarValue};
use datafusion::logical_expr::{AggregateUDF, Expr, col, lit};

#[derive(Debug, Clone)]
pub(super) enum TestNavigationAggregate {
    First,
    Last,
    Prev {
        depth: usize,
        default_value: ScalarValue,
    },
}

pub(super) fn make_managed_aggregate(
    symbol: &str,
    idx: usize,
    expr: Expr,
) -> ManagedAggregate {
    let Expr::AggregateFunction(func) = expr else {
        panic!("expected aggregate function")
    };
    ManagedAggregate {
        id: idx,
        func,
        symbol: Some(symbol.to_string()),
    }
}

pub(super) fn make_vm_sum_aggregate(
    symbol: &str,
    idx: usize,
    col_name: &str,
) -> ManagedAggregate {
    use datafusion::functions_aggregate::sum::sum;

    make_managed_aggregate(symbol, idx, sum(col(col_name)))
}

pub(super) fn make_same_name_custom_aggregate(
    symbol: &str,
    idx: usize,
    col_name: &str,
    name: &'static str,
) -> ManagedAggregate {
    let mut aggregate = make_vm_sum_aggregate(symbol, idx, col_name);
    aggregate.func.func =
        Arc::new(AggregateUDF::new_from_impl(SameNameCustomAggregate {
            name,
        }));
    aggregate
}

pub(super) fn make_vm_max_aggregate(
    symbol: &str,
    idx: usize,
    col_name: &str,
) -> ManagedAggregate {
    use datafusion::functions_aggregate::min_max::max;

    make_managed_aggregate(symbol, idx, max(col(col_name)))
}

pub(super) fn make_vm_prev_aggregate(
    symbol: &str,
    idx: usize,
    col_name: &str,
    classifier_column: &str,
) -> ManagedAggregate {
    make_vm_navigation_aggregate(
        Some(symbol),
        idx,
        col_name,
        classifier_column,
        TestNavigationAggregate::Prev {
            depth: 1,
            default_value: ScalarValue::Null,
        },
    )
}

pub(super) fn make_vm_navigation_aggregate(
    symbol: Option<&str>,
    idx: usize,
    col_name: &str,
    classifier_column: &str,
    navigation: TestNavigationAggregate,
) -> ManagedAggregate {
    use datafusion::functions_aggregate::count::count;

    let Expr::AggregateFunction(mut func) = count(col(col_name)) else {
        panic!("expected aggregate function");
    };
    let (udaf, args) = match navigation {
        TestNavigationAggregate::First => {
            (crate::functions::udaf::mr_first_udaf(), vec![col(col_name)])
        }
        TestNavigationAggregate::Last => {
            (crate::functions::udaf::mr_last_udaf(), vec![col(col_name)])
        }
        TestNavigationAggregate::Prev {
            depth,
            default_value,
        } => (
            crate::functions::udaf::mr_prev_udaf(),
            vec![
                col(col_name),
                lit(ScalarValue::UInt64(Some(depth as u64))),
                lit(default_value),
                lit(true),
                col(classifier_column),
            ],
        ),
    };
    func.func = udaf;
    func.params.args = args;
    func.params.distinct = false;
    func.params.filter = None;
    func.params.order_by.clear();
    func.params.null_treatment = None;

    ManagedAggregate {
        id: idx,
        func,
        symbol: symbol.map(str::to_string),
    }
}

pub(super) fn make_int64_schema() -> DFSchema {
    let schema = Schema::new(vec![Field::new("value", DataType::Int64, false)]);
    DFSchema::try_from(Arc::new(schema)).unwrap()
}
