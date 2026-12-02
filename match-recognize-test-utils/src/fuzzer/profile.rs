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

//! Risk-focused seeded generation profiles.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FuzzProfile {
    /// Balanced generation across the normal search space.
    #[default]
    Balanced,
    /// Favor aggregate/navigation-heavy DEFINE predicates.
    DeferredHeavy,
    /// Favor empty-match row modes and empty-capable patterns.
    EmptyHeavy,
    /// Favor non-default AFTER MATCH SKIP strategies.
    SkipHeavy,
    /// Favor exclusion patterns.
    ExclusionHeavy,
    /// Favor optimizer-sensitive alternation, grouping, PERMUTE, and repetition.
    OptimizerHeavy,
    /// Favor inputs that cross common batch boundaries.
    BoundaryHeavy,
    /// Favor Deferred history reconstruction over branchy repeated paths.
    PathHistoryHeavy,
    /// Favor decimal, date, and text aggregate/navigation expressions.
    TypeSurfaceHeavy,
    /// Favor DataFusion-only metadata functions in comparison runs.
    MetadataHeavy,
}

impl FuzzProfile {
    pub const ALL: [Self; 10] = [
        Self::Balanced,
        Self::DeferredHeavy,
        Self::EmptyHeavy,
        Self::SkipHeavy,
        Self::ExclusionHeavy,
        Self::OptimizerHeavy,
        Self::BoundaryHeavy,
        Self::PathHistoryHeavy,
        Self::TypeSurfaceHeavy,
        Self::MetadataHeavy,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::DeferredHeavy => "deferred-heavy",
            Self::EmptyHeavy => "empty-heavy",
            Self::SkipHeavy => "skip-heavy",
            Self::ExclusionHeavy => "exclusion-heavy",
            Self::OptimizerHeavy => "optimizer-heavy",
            Self::BoundaryHeavy => "boundary-heavy",
            Self::PathHistoryHeavy => "path-history-heavy",
            Self::TypeSurfaceHeavy => "type-surface-heavy",
            Self::MetadataHeavy => "metadata-heavy",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|profile| profile.name() == name)
    }
}

impl fmt::Display for FuzzProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
