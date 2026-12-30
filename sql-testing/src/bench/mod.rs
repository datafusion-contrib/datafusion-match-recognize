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

//! Unified counterbalanced benchmarking statistics, memory limits, and
//! DataFusion OOM classification helpers.

pub mod memory;

use datafusion::common::DataFusionError;

pub use memory::CliMemoryLimit;

/// Compute slot execution order for `iteration` across `num_engines` engines
/// using AB / BA (or ABC / CBA) counterbalancing.
pub fn counterbalanced_order(iteration: usize, num_engines: usize) -> Vec<usize> {
    if iteration.is_multiple_of(2) {
        (0..num_engines).collect()
    } else {
        (0..num_engines).rev().collect()
    }
}

/// Compute the median of finite samples (averages the middle two on even length).
pub fn median(samples: &[f64]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some((sorted[mid - 1] + sorted[mid]) * 0.5)
    } else {
        Some(sorted[mid])
    }
}

/// Compute nearest-rank percentile (`p` in `0.0..=1.0`) over `samples`.
pub fn percentile(samples: &[f64], p: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = ((p.clamp(0.0, 1.0) * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    Some(sorted[rank])
}

/// Compute interquartile range (`Q3 - Q1`) over `samples`.
pub fn iqr(samples: &[f64]) -> f64 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[sorted.len() * 3 / 4] - sorted[sorted.len() / 4]).max(0.0)
}

/// Compute the geometric mean of positive ratios (`exp(mean(ln(r)))`).
/// Non-positive inputs are clamped to [`f64::MIN_POSITIVE`] to avoid `NaN`.
pub fn geomean(ratios: &[f64]) -> Option<f64> {
    if ratios.is_empty() {
        return None;
    }
    let sum_ln: f64 = ratios
        .iter()
        .map(|&r| if r > 0.0 { r } else { f64::MIN_POSITIVE }.ln())
        .sum();
    Some((sum_ln / ratios.len() as f64).exp())
}

/// Check whether a [`DataFusionError`] (walking its source chain) represents
/// memory-pool exhaustion (`ResourcesExhausted`).
pub fn is_datafusion_oom(err: &DataFusionError) -> bool {
    matches!(err.find_root(), DataFusionError::ResourcesExhausted(_))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_and_counterbalancing() {
        assert_eq!(counterbalanced_order(0, 3), vec![0, 1, 2]);
        assert_eq!(counterbalanced_order(1, 3), vec![2, 1, 0]);
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 0.5), Some(2.0));
        assert_eq!(iqr(&[1.0, 2.0, 3.0, 4.0]), 2.0);
        assert!((geomean(&[2.0, 8.0]).unwrap() - 4.0).abs() < 1e-12);
    }
}
