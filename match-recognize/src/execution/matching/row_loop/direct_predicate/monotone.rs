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

//! Prove that a rejected exit stays rejected when prefix rows are removed.
use super::*;
use crate::execution::matching::program::validated_vm::{
    BoundRegisterWriter, DecimalUpdate, RegisterUpdate, WordUpdate,
};
use crate::planning::integer_range;

use Polarity::{Any, Down, Fixed, Up};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Polarity {
    Fixed,
    Up,
    Down,
    Any,
}

impl Polarity {
    fn reverse(self) -> Self {
        match self {
            Up => Down,
            Down => Up,
            other => other,
        }
    }

    fn combine(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Fixed, p) | (p, Fixed) => p,
            (a, b) if a == b => a,
            _ => Any,
        }
    }

    fn scaled(self, (lo, hi): Bounds) -> Self {
        if self == Fixed || lo >= 0 {
            self
        } else if hi <= 0 {
            self.reverse()
        } else {
            Any
        }
    }

    fn writer(w: &BoundRegisterWriter) -> Self {
        use RegisterUpdate::{Decimal, Inc, Word};
        use WordUpdate::*;
        match w.update {
            Word(Min | MinU64 | MinF32 | MinF64) | Decimal(DecimalUpdate::Min) => Up,
            Word(Max | MaxU64 | MaxF32 | MaxF64) | Decimal(DecimalUpdate::Max) | Inc => {
                Down
            }
            _ => Any,
        }
    }
}

type Bounds = (i128, i128);

// Direction, typed domain (literals are already bound), and integer bounds.
#[derive(Clone, Copy)]
struct Term(Polarity, Option<VmScalarType>, Option<Bounds>);

impl Term {
    fn unary(self, op: Unary) -> Option<Self> {
        use VmScalarType::{Bool, Float64};
        use VmUnaryOp::{CheckedNeg, IsTrue, Neg, Not};

        let Self(p, _, bounds) = self;
        Some(match op {
            // Bound integer casts only widen. Float32 widening can quiet
            // NaNs and change their payload order.
            Unary::Cast(t) if integer_range(&t.arrow_type()).is_some() => {
                Self(p, Some(t), bounds)
            }
            Unary::Cast(t) if p == Fixed || (t == Float64 && bounds.is_some()) => {
                Self(p, Some(t), None)
            }
            Unary::Operator(Neg | CheckedNeg, t) => {
                return Self(Fixed, None, Some((0, 0))).binary(VmBinaryOp::Sub, t, self);
            }
            Unary::Operator(IsTrue, _) => Self(p, Some(Bool), None),
            Unary::Operator(Not, _) | Unary::NullTest(_) if p == Fixed => {
                Self(Fixed, Some(Bool), None)
            }
            _ => return None,
        })
    }

    fn binary(self, op: VmBinaryOp, ty: VmScalarType, rhs: Self) -> Option<Self> {
        use VmBinaryOp::*;
        let Self(a, at, ar) = self;
        let Self(b, bt, br) = rhs;
        if ty == VmScalarType::Bool {
            let dir = match op {
                And | Or => a.combine(b),
                _ if a == Fixed && b == Fixed => Fixed,
                // A varying Boolean can move between FALSE and NULL.
                _ if at == Some(ty) || bt == Some(ty) => Any,
                Ge | Gt => a.combine(b.reverse()),
                Le | Lt => b.combine(a.reverse()),
                _ => Any,
            };
            return matches!(dir, Down | Fixed).then_some(Self(dir, Some(ty), None));
        }
        // Even infallible operations can wrap. Check each intermediate
        // against the declared width before a following cast can widen it.
        let (min, max) = integer_range(&ty.arrow_type())?;
        let ((x, y), (u, v)) = (ar?, br?);
        let (dir, lo, hi) = match op {
            Add => (a.combine(b), x.checked_add(u)?, y.checked_add(v)?),
            Sub => (a.combine(b.reverse()), x.checked_sub(v)?, y.checked_sub(u)?),
            Mul => {
                let products = [
                    x.checked_mul(u)?,
                    x.checked_mul(v)?,
                    y.checked_mul(u)?,
                    y.checked_mul(v)?,
                ];
                let dir = a.scaled((u, v)).combine(b.scaled((x, y)));
                (dir, *products.iter().min()?, *products.iter().max()?)
            }
            _ => return None,
        };
        (min <= lo && hi <= max).then_some(Self(dir, Some(ty), Some((lo, hi))))
    }
}

impl BoundPredicate {
    /// Numeric directions describe non-NULL values. A shrinking input may
    /// lose its last non-NULL extremum, so only strict operations may feed a
    /// comparison. For Booleans Down means only that TRUE cannot be gained.
    pub(crate) fn rejects_subsets<'a>(
        &self,
        writers: impl Iterator<Item = &'a BoundRegisterWriter> + Clone,
    ) -> bool {
        let mut stack = Vec::<Term>::with_capacity(self.max_stack);
        for &op in &self.ops {
            let value = match op {
                Op::Read(i) => match &self.sources[i as usize] {
                    Source::Column(_, ty) => {
                        Term(Fixed, Some(*ty), integer_range(&ty.arrow_type()))
                    }
                    Source::ColumnAsF64(_) => {
                        Term(Fixed, Some(VmScalarType::Float64), None)
                    }
                    Source::Const(v) => {
                        let n = match v {
                            PrimitiveValue::I64(n) => Some(i128::from(*n)),
                            PrimitiveValue::U64(n) => Some(i128::from(*n)),
                            _ => None,
                        };
                        Term(Fixed, None, n.map(|n| (n, n)))
                    }
                    Source::Literal(_) => Term(Fixed, None, None),
                    Source::Managed(_, cell, ty) => {
                        let (BoundStateSource::Register { slot }
                        | BoundStateSource::RegisterD128 { slot }) = cell.source()
                        else {
                            return false;
                        };
                        let dir = writers
                            .clone()
                            .filter(|w| w.slot == *slot)
                            .map(Polarity::writer)
                            .reduce(Polarity::combine)
                            .unwrap_or(Any);
                        Term(dir, Some(*ty), integer_range(&ty.arrow_type()))
                    }
                    _ => return false,
                },
                Op::Unary(op) => {
                    let Some(v) = stack.pop().and_then(|v| v.unary(op)) else {
                        return false;
                    };
                    v
                }
                Op::Binary(op, ty) => {
                    let rhs = stack.pop().expect("bound right operand");
                    let Some(v) = stack.pop().and_then(|v| v.binary(op, ty, rhs)) else {
                        return false;
                    };
                    v
                }
                // Follow both operands to the matching AND/OR. Short circuit
                // changes only evaluation work, covered by the skip gate.
                Op::Guard { .. } => continue,
                // COALESCE can turn a newly empty extremum into a winner.
                Op::GuardNotNull { .. } | Op::Pop => return false,
            };
            if value.0 == Any {
                return false;
            }
            stack.push(value);
        }
        matches!(stack.as_slice(), [Term(Down, Some(VmScalarType::Bool), _)])
    }
}
