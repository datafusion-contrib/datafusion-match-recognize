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

//! Execution metrics for [`crate::HashGroupedOrderExec`].

use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, SpillMetrics, Time,
};

/// Partition-scoped execution metrics published by [`crate::HashGroupedOrderExec`].
#[derive(Debug, Clone)]
pub struct HashGroupedOrderMetrics {
    /// Standard DataFusion baseline metrics (`output_rows`, `elapsed_compute`).
    pub baseline: BaselineMetrics,
    /// DataFusion spill metrics (`spill_count`, `spilled_bytes`, `spilled_rows`).
    pub spill: SpillMetrics,
    /// Distinct logical partition groups observed across in-memory runs.
    pub groups_total: Count,
    /// Logical partition groups eliminated pre-sort by a `PartitionMaskExtractor`.
    pub groups_pruned_pre_sort: Count,
    /// Input rows eliminated pre-sort because their partition failed pruning.
    pub rows_pruned_pre_sort: Count,
    /// Surviving logical partitions whose rows were already sorted (`0` comparisons).
    pub groups_sort_skipped_already_ordered: Count,
    /// Partitions or overflow buckets delegated to external `SortExec`.
    pub external_sort_fallbacks: Count,
    /// Wall time spent in Pass 1 (hash-grouping + optional bitmask accumulation).
    pub ingest_time: Time,
    /// Wall time spent in Pass 3 (per-partition L1 sort + coalesced batch gather).
    pub sort_gather_time: Time,
}

impl HashGroupedOrderMetrics {
    /// Register all metrics for one physical input partition.
    pub fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            baseline: BaselineMetrics::new(metrics, partition),
            spill: SpillMetrics::new(metrics, partition),
            groups_total: MetricBuilder::new(metrics)
                .counter("hash_groups_total", partition),
            groups_pruned_pre_sort: MetricBuilder::new(metrics)
                .counter("hash_groups_pruned_pre_sort", partition),
            rows_pruned_pre_sort: MetricBuilder::new(metrics)
                .counter("hash_rows_pruned_pre_sort", partition),
            groups_sort_skipped_already_ordered: MetricBuilder::new(metrics)
                .counter("hash_groups_sort_skipped_already_ordered", partition),
            external_sort_fallbacks: MetricBuilder::new(metrics)
                .counter("hash_group_external_sort_fallbacks", partition),
            ingest_time: MetricBuilder::new(metrics)
                .subset_time("hash_group_ingest_time", partition),
            sort_gather_time: MetricBuilder::new(metrics)
                .subset_time("hash_group_sort_gather_time", partition),
        }
    }
}
