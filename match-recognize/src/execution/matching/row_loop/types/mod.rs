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

//! Candidate, navigation, and aggregate state used by NFA transition execution.
//!
//! [`ActiveNFAState`] keeps the fixed candidate header and register file inline;
//! [`ActiveThread`] owns copy-on-write navigation values. Register-only
//! and DataFusion-accumulator queries share one [`ActiveThread`] layout.

use datafusion::common::Result;

#[cfg(test)]
mod accumulator_memory_tests;

mod active_thread;

mod navigation_view;
mod shared_sets;

pub use active_thread::ActiveNFAState;
pub use active_thread::ActiveThread;

pub(crate) use navigation_view::{
    NavigationDatum, NavigationLookup, NavigationReadView, PackedNavigationLayout,
    PackedNavigationRead, PackedNavigationUpdate,
};
pub use shared_sets::{
    AccumulatorSet, LabeledPositionTrackingSet, PositionTrackingSet, PrimitiveValueSet,
    SharedAccumulatorSet,
};
#[cfg(test)]
pub(crate) use shared_sets::{
    reset_shared_copy_counts_for_test, shared_copy_counts_for_test,
};

/// Fallible position-tracking comparison with completed-work accounting.
#[inline]
fn try_compare_position_tracking<E: crate::core::PositionHistoryEntry>(
    a: Option<&shared_sets::HistoryTable<E>>,
    b: Option<&shared_sets::HistoryTable<E>>,
    completed: &mut impl FnMut(usize) -> Result<()>,
) -> Result<bool> {
    match (a, b) {
        (Some(pa), Some(pb)) => {
            if pa.shares_storage(pb) {
                completed(1)?;
                return Ok(true);
            }
            if pa.iter().len() != pb.iter().len() {
                completed(1)?;
                return Ok(false);
            }
            if pa.iter().len() == 0 {
                completed(1)?;
                return Ok(true);
            }
            for (left, right) in pa.iter().zip(pb.iter()) {
                if !left.try_eq(right, completed)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (None, None) => {
            completed(1)?;
            Ok(true)
        }
        _ => {
            completed(1)?;
            Ok(false)
        }
    }
}

pub(crate) use shared_sets::{AccountedCowSlice, SharedRegisterFrame};

#[cfg(test)]
pub(crate) use shared_sets::SharedNavigationFrame;
