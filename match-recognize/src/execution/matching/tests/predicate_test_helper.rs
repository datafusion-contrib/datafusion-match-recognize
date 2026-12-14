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

//! Compile execution test_cases through the same source expression compiler as SQL.

use crate::core::{MatchMetadataColumn, managed_aggregate_col_name};
use crate::planning::predicate::{
    DirectPredicatePlan, VmColumn, VmCompileContext, VmScalarType, VmSourceRef,
    compile_direct_predicate,
};
use datafusion::logical_expr::{Expr, col, lit};

pub(crate) fn compile(
    expr: Expr,
    managed: &[VmScalarType],
    rows: Vec<(&str, VmScalarType)>,
) -> DirectPredicatePlan {
    let mut context = VmCompileContext::default();
    for (name, ty) in rows {
        context.columns.insert(name.into(), VmColumn::Row(ty));
    }
    context.columns.insert(
        MatchMetadataColumn::MatchNumber.to_string(),
        VmColumn::Bound(VmSourceRef::MatchNumber),
    );
    context.columns.insert(
        MatchMetadataColumn::MatchSequenceNumber.to_string(),
        VmColumn::Bound(VmSourceRef::MatchSequenceNumber),
    );
    for (slot, &ty) in managed.iter().enumerate() {
        context.columns.insert(
            managed_aggregate_col_name(slot),
            VmColumn::Bound(VmSourceRef::ManagedSlot {
                slot_idx: slot.try_into().unwrap(),
                ty,
            }),
        );
    }
    compile_direct_predicate(&expr, &context).unwrap()
}

pub(crate) fn positive_match_number() -> DirectPredicatePlan {
    compile(col("__mr_match_number").gt_eq(lit(1_i64)), &[], vec![])
}

pub(crate) fn static_boolean(index: usize, scalar: bool) -> DirectPredicatePlan {
    let index = index.try_into().unwrap();
    let source = if scalar {
        VmSourceRef::StaticScalar {
            scalar_idx: index,
            ty: VmScalarType::Bool,
        }
    } else {
        VmSourceRef::StaticPredicate { bool_idx: index }
    };
    let mut context = VmCompileContext::default();
    context
        .columns
        .insert("flag".into(), VmColumn::Bound(source));
    compile_direct_predicate(&col("flag"), &context).unwrap()
}
