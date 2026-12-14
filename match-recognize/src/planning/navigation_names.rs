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

//! Map navigation kinds to concrete implementations for lowering and recognition.

use std::sync::Arc;

use crate::functions::navigation_common::NavigationKind;
use crate::functions::{udaf, udwf};
use datafusion::functions_aggregate::first_last;
use datafusion::functions_window::{lead_lag, nth_value};
use datafusion::logical_expr::{AggregateUDF, WindowFunctionDefinition, WindowUDF};

impl NavigationKind {
    const ALL: [Self; 4] = [Self::First, Self::Last, Self::Prev, Self::Next];

    /// Zero-offset FIRST/LAST use native aggregates.
    pub(super) fn internal_udaf(self) -> Arc<AggregateUDF> {
        match self {
            Self::First => first_last::first_value_udaf(),
            Self::Last => first_last::last_value_udaf(),
            Self::Prev | Self::Next => self.matcher_udaf(),
        }
    }

    pub(super) fn matcher_udaf(self) -> Arc<AggregateUDF> {
        match self {
            Self::First => udaf::mr_first_offset_udaf(),
            Self::Last => udaf::mr_last_offset_udaf(),
            Self::Prev => udaf::mr_prev_udaf(),
            Self::Next => udaf::mr_next_udaf(),
        }
    }

    pub(super) fn matcher_udwf(self) -> Arc<WindowUDF> {
        match self {
            Self::First => udwf::mr_first_udwf(),
            Self::Last => udwf::mr_last_udwf(),
            Self::Prev => udwf::mr_prev_udwf(),
            Self::Next => udwf::mr_next_udwf(),
        }
    }

    pub(super) fn standard_udwf(self) -> Arc<WindowUDF> {
        match self {
            Self::First => nth_value::first_value_udwf(),
            Self::Last => nth_value::last_value_udwf(),
            Self::Prev => lead_lag::lag_udwf(),
            Self::Next => lead_lag::lead_udwf(),
        }
    }

    pub(super) fn from_aggregate_udf(source: &AggregateUDF) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| {
            source == kind.internal_udaf().as_ref()
                || kind.is_edge() && source == kind.matcher_udaf().as_ref()
        })
    }

    pub(super) fn from_window_udf(source: &WindowUDF) -> Option<Self> {
        // Native LAG/LEAD operate on the input partition, not the matched rows.
        Self::ALL.into_iter().find(|kind| {
            source == kind.matcher_udwf().as_ref()
                || kind.is_edge() && source == kind.standard_udwf().as_ref()
        })
    }

    pub(super) fn from_window_definition(fun: &WindowFunctionDefinition) -> Option<Self> {
        match fun {
            WindowFunctionDefinition::AggregateUDF(udaf) => {
                Self::from_aggregate_udf(udaf)
            }
            WindowFunctionDefinition::WindowUDF(udwf) => Self::from_window_udf(udwf),
        }
    }
}
