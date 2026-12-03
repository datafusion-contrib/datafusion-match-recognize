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

//! Configuration types for [`crate::HashGroupedOrderExec`].

use std::time::Duration;

use datafusion::common::{Result, plan_err};

/// Order in which distinct logical partitions are emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupEmitOrder {
    /// Emit surviving partitions in hash-table order without sorting partition keys.
    ///
    /// This avoids `O(G log G)` key sorting and enables radix hash-partitioned
    /// spilling when a consumer does not require inter-partition ordering.
    #[default]
    Unordered,
    /// Sort the `G` surviving distinct partition keys in `O(G log G)` before
    /// emitting partitions, satisfying DataFusion's `[partition_by..., order_by...]`
    /// output ordering contract directly.
    PartitionKeyOrder,
}

/// Hint describing whether the input stream is already ordered by `order_by`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputOrderHint {
    /// Input rows are not globally ordered by `order_by`; sort each surviving
    /// partition independently in L1 cache (with an `O(n_g)` already-sorted skip).
    #[default]
    Unsorted,
    /// Input rows are already globally ordered by `order_by` within each physical
    /// partition; rows within each hash group arrive in sorted order so per-partition
    /// sorting is skipped completely.
    Linear,
}

/// Spilling and heavy-hitter skew configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpillConfig {
    /// Number of radix hash-partition spill buckets (must be a power of two >= 2).
    pub radix_buckets: usize,
    /// Maximum recursive radix re-partitioning depth before falling back to
    /// DataFusion's external `SortExec`.
    pub max_spill_depth: usize,
    /// Number of rows accumulated per radix bucket before flushing a spill chunk.
    pub spill_buffer_rows: usize,
    /// If a single group occupies at least this fraction of a spilled bucket that
    /// still exceeds memory, treat it as a heavy hitter and delegate to external sort.
    pub heavy_hitter_fraction: f64,
}

impl Default for SpillConfig {
    fn default() -> Self {
        Self {
            radix_buckets: 16,
            max_spill_depth: 3,
            spill_buffer_rows: 4096,
            heavy_hitter_fraction: 0.75,
        }
    }
}

impl SpillConfig {
    /// Validate spill tuning parameters.
    pub fn validate(&self) -> Result<()> {
        if self.radix_buckets < 2 || !self.radix_buckets.is_power_of_two() {
            return plan_err!(
                "HashGroupedOrder SpillConfig::radix_buckets must be a power of two >= 2, got {}",
                self.radix_buckets
            );
        }
        if self.spill_buffer_rows == 0 {
            return plan_err!(
                "HashGroupedOrder SpillConfig::spill_buffer_rows must be > 0"
            );
        }
        if !(0.0..=1.0).contains(&self.heavy_hitter_fraction) {
            return plan_err!(
                "HashGroupedOrder SpillConfig::heavy_hitter_fraction must be in [0.0, 1.0], got {}",
                self.heavy_hitter_fraction
            );
        }
        Ok(())
    }
}

/// Cooperative yielding budget for CPU-intensive ingest, scatter, and sort phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CooperativeBudget {
    /// Maximum input rows processed per scatter or ingest work quantum before
    /// checking whether to yield cooperatively.
    pub rows_per_quantum: usize,
    /// Optional wall-time slice per `poll_next` before voluntarily yielding back
    /// to the async executor. `None` disables time-based yielding (chunk boundaries
    /// still yield when `yield_every_quantum` is set, e.g. in tests).
    pub poll_time_slice: Option<Duration>,
    /// Always yield after every work quantum (intended for deterministic
    /// cooperative-resumption tests).
    pub yield_every_quantum: bool,
}

impl Default for CooperativeBudget {
    fn default() -> Self {
        Self {
            rows_per_quantum: 8192,
            poll_time_slice: Some(Duration::from_millis(2)),
            yield_every_quantum: false,
        }
    }
}

impl CooperativeBudget {
    /// Validate cooperative budget settings.
    pub fn validate(&self) -> Result<()> {
        if self.rows_per_quantum == 0 {
            return plan_err!(
                "HashGroupedOrder CooperativeBudget::rows_per_quantum must be > 0"
            );
        }
        Ok(())
    }
}

/// Full configuration for [`crate::HashGroupedOrderExec`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HashGroupedOrderConfig {
    /// Whether emitted partitions are ordered by partition keys or left in hash order.
    pub emit_order: GroupEmitOrder,
    /// Whether the input stream is already globally ordered by `order_by`.
    pub input_order_hint: InputOrderHint,
    /// Optional override for output coalesced batch size (`None` uses session `batch_size`).
    pub target_batch_size: Option<usize>,
    /// Spilling and heavy-hitter skew settings.
    pub spill: SpillConfig,
    /// Cooperative yielding settings.
    pub cooperative: CooperativeBudget,
}

impl HashGroupedOrderConfig {
    /// Validate all nested configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if let Some(size) = self.target_batch_size
            && size == 0
        {
            return plan_err!(
                "HashGroupedOrder target_batch_size must be > 0 when specified"
            );
        }
        self.spill.validate()?;
        self.cooperative.validate()?;
        Ok(())
    }
}
