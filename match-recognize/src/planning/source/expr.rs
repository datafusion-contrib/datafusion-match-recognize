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

use std::fmt;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Column, Result, ScalarValue};
use datafusion::logical_expr::{Expr, Operator, expr};

type MatchCaseBranch<Input, InputColumn, PatternField, CastType> = (
    MatchExpr<Input, InputColumn, PatternField, CastType>,
    MatchExpr<Input, InputColumn, PatternField, CastType>,
);

/// Expression syntax shared by all importers before and after binding.
///
/// The type parameters describe the format-specific leaves: an input
/// expression, an input column, a pattern-qualified field, and a cast type. SQL
/// uses parser values for those leaves. After binding, the same tree contains
/// DataFusion expressions, resolved columns, and Arrow data types. Importers
/// therefore share one recursive expression structure.
#[derive(Clone, Debug, PartialEq)]
pub enum MatchExpr<Input, InputColumn, PatternField, CastType = DataType> {
    /// An importer-native expression over ordinary input columns.
    InputExpr(Input),
    /// One ordinary input-column reference represented by the importer.
    InputColumn(InputColumn),
    /// One input field qualified by a row-pattern symbol.
    PatternField(PatternField),
    /// A `MATCH_RECOGNIZE` metadata function call.
    Metadata(MatchMetadataFunction),
    /// A pattern-aware navigation call.
    Navigation(MatchNavigation<Input, InputColumn, PatternField, CastType>),
    /// A match-aware aggregate call.
    Aggregate(MatchAggregateCall<Input, InputColumn, PatternField, CastType>),
    /// An expression with an output alias.
    Alias {
        /// Expression being named.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Alias assigned to the expression.
        name: String,
    },
    /// A scalar function resolved during lowering.
    ScalarFunction {
        /// Registry name or reserved built-in identity.
        name: String,
        /// Function arguments in source order.
        args: Vec<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    },
    /// A unary Boolean or arithmetic expression.
    Unary {
        /// Unary operator.
        op: MatchUnaryOperator,
        /// Operand.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    },
    /// A binary expression using a DataFusion operator.
    Binary {
        /// Left operand.
        left: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// DataFusion binary operator.
        op: Operator,
        /// Right operand.
        right: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    },
    /// A SQL `LIKE`, `ILIKE`, or `SIMILAR TO` predicate.
    Like {
        /// Whether the predicate is negated.
        negated: bool,
        /// Value being tested.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Pattern expression.
        pattern: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Optional single-character escape.
        escape_char: Option<char>,
        /// Whether the comparison ignores case.
        case_insensitive: bool,
        /// Whether this uses `SIMILAR TO` rather than `LIKE`.
        similar: bool,
    },
    /// A searched or simple SQL `CASE` expression.
    Case {
        /// Simple-`CASE` base expression; `None` denotes searched `CASE`.
        expr: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
        /// Ordered `(WHEN, THEN)` branches.
        when_then: Vec<MatchCaseBranch<Input, InputColumn, PatternField, CastType>>,
        /// Optional `ELSE` expression.
        else_expr: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
    },
    /// An SQL null or truth-value predicate.
    Predicate {
        /// Predicate applied to `expr`.
        kind: MatchPredicateKind,
        /// Predicate input.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    },
    /// An inclusive range predicate.
    Between {
        /// Value being tested.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Whether this is `NOT BETWEEN`.
        negated: bool,
        /// Inclusive lower bound.
        low: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Inclusive upper bound.
        high: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    },
    /// A list-membership predicate.
    InList {
        /// Value being tested.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Candidate values.
        list: Vec<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Whether this is `NOT IN`.
        negated: bool,
    },
    /// An explicit cast with DataFusion SQL semantics after binding.
    ///
    /// In particular, an Int64 value cast to a nanosecond timestamp counts as
    /// seconds. This applies to every frontend supplying [`BoundMatchExpr`].
    Cast {
        /// Value being cast.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Importer-specific target type, resolved to Arrow [`DataType`] by binding.
        data_type: CastType,
    },
    /// A typed DataFusion scalar literal.
    Literal(ScalarValue),
}

/// Source expression after every importer-specific leaf has been bound to
/// DataFusion and Arrow types.
pub type BoundMatchExpr = MatchExpr<Expr, Column, MatchPatternFieldRef>;

/// A bound input column qualified by a row-pattern symbol.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatchPatternFieldRef {
    /// Declared pattern-symbol name.
    pub symbol: String,
    /// Resolved input column.
    pub column: Column,
}

/// Metadata values available inside a `MATCH_RECOGNIZE` request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MatchMetadataFunction {
    /// Name of the symbol that classified the row.
    Classifier,
    /// One-based selected-match number within the partition.
    MatchNumber,
    /// One-based row position within the match.
    MatchSequenceNumber,
    /// Whether the row was consumed inside an exclusion block.
    Excluded,
}

/// Pattern-aware navigation syntax shared by source importers.
#[derive(Clone, Debug, PartialEq)]
pub enum MatchNavigation<Input, InputColumn, PatternField, CastType = DataType> {
    /// First value in the call's row domain.
    First {
        /// Navigated value expression.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Optional logical offset expression; `None` defaults to `0`.
        offset: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
    },
    /// Last value in the call's row domain.
    Last {
        /// Navigated value expression.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Optional logical offset expression; `None` defaults to `0`.
        offset: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
    },
    /// Value at an earlier row.
    Prev {
        /// Navigated value expression.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Optional offset expression; `None` selects the function default.
        offset: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
        /// Optional out-of-range result; `None` means a typed SQL null.
        default: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
    },
    /// Value at a later row.
    Next {
        /// Navigated value expression.
        expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
        /// Optional offset expression; `None` selects the function default.
        offset: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
        /// Optional out-of-range result; `None` means a typed SQL null.
        default: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
    },
}

/// Source representation of one match-aware aggregate call.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchAggregateCall<Input, InputColumn, PatternField, CastType = DataType> {
    /// Function name resolved through the planning context during lowering.
    pub name: String,
    /// Positional arguments in source order.
    pub args: Vec<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    /// Whether duplicate input values are removed.
    pub distinct: bool,
    /// Optional aggregate filter.
    pub filter: Option<Box<MatchExpr<Input, InputColumn, PatternField, CastType>>>,
    /// Aggregate-local ordering.
    pub order_by: Vec<MatchExprSort<Input, InputColumn, PatternField, CastType>>,
    /// Explicit `IGNORE NULLS` or `RESPECT NULLS`, when supplied.
    pub null_treatment: Option<expr::NullTreatment>,
    /// Symbol for `COUNT(symbol.*)`; when present, `args` must be empty and
    /// `distinct` must be false.
    pub wildcard_symbol: Option<String>,
}

/// Source expression plus aggregate-local sort options.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchExprSort<Input, InputColumn, PatternField, CastType = DataType> {
    /// Sort-key expression.
    pub expr: Box<MatchExpr<Input, InputColumn, PatternField, CastType>>,
    /// `true` for ascending order, `false` for descending order.
    pub asc: bool,
    /// `true` when null keys sort first.
    pub nulls_first: bool,
}

/// Bound pattern-aware navigation call.
pub type BoundMatchNavigation = MatchNavigation<Expr, Column, MatchPatternFieldRef>;
/// Bound match-aware aggregate call.
pub type BoundMatchAggregateCall = MatchAggregateCall<Expr, Column, MatchPatternFieldRef>;
/// Bound aggregate-local sort expression.
pub type BoundMatchExprSort = MatchExprSort<Expr, Column, MatchPatternFieldRef>;

/// SQL null and truth-value predicates represented independently of a parser.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MatchPredicateKind {
    /// `IS NULL`.
    IsNull,
    /// `IS NOT NULL`.
    IsNotNull,
    /// `IS TRUE`.
    IsTrue,
    /// `IS FALSE`.
    IsFalse,
    /// `IS UNKNOWN`.
    IsUnknown,
    /// `IS NOT TRUE`.
    IsNotTrue,
    /// `IS NOT FALSE`.
    IsNotFalse,
    /// `IS NOT UNKNOWN`.
    IsNotUnknown,
}

/// Unary operators represented independently of a parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatchUnaryOperator {
    /// Boolean `NOT`.
    Not,
    /// Arithmetic unary minus.
    Minus,
    /// Arithmetic unary plus.
    Plus,
}

/// Guard one expression so early errors tear down deep binary trees iteratively.
struct ExprDropGuard<I, C, P, T>(Option<MatchExpr<I, C, P, T>>);

impl<I, C, P, T> ExprDropGuard<I, C, P, T> {
    fn new(expr: MatchExpr<I, C, P, T>) -> Self {
        Self(Some(expr))
    }

    fn as_mut(&mut self) -> &mut MatchExpr<I, C, P, T> {
        self.0.as_mut().expect("guarded expression")
    }

    fn into_inner(mut self) -> MatchExpr<I, C, P, T> {
        self.0.take().expect("guarded expression")
    }
}

impl<I, C, P, T> Drop for ExprDropGuard<I, C, P, T> {
    fn drop(&mut self) {
        if let Some(expr) = self.0.take() {
            expr.drop_binary_tree();
        }
    }
}

/// Keep pending and completed structured children safe on fallible traversals.
struct SourceChildren<I, C, P, T>(Vec<MatchExpr<I, C, P, T>>);

impl<I, C, P, T> Drop for SourceChildren<I, C, P, T> {
    fn drop(&mut self) {
        for expr in self.0.drain(..) {
            expr.drop_binary_tree();
        }
    }
}

impl<I, C, P, T> SourceChildren<I, C, P, T> {
    fn try_map<BI, BC, BP, BT>(
        mut self,
        mut map: impl FnMut(MatchExpr<I, C, P, T>) -> Result<MatchExpr<BI, BC, BP, BT>>,
    ) -> Result<Vec<MatchExpr<BI, BC, BP, BT>>> {
        self.0.reverse();
        let mut completed = SourceChildren(Vec::with_capacity(self.0.len()));
        while let Some(child) = self.0.pop() {
            completed.0.push(map(child)?);
        }
        Ok(std::mem::take(&mut completed.0))
    }
}

impl<Input, InputColumn, PatternField, CastType>
    MatchExpr<Input, InputColumn, PatternField, CastType>
{
    /// Consume a binary tree without recursive descent through binary operators.
    /// Nonbinary operands reach `leaf` in left-to-right order; `combine` preserves
    /// the original tree shape. The first leaf error stops the fold and tears down
    /// unvisited operands and partially combined values iteratively.
    pub(crate) fn try_fold_binary<T>(
        self,
        mut leaf: impl FnMut(Self) -> Result<T>,
        mut combine: impl FnMut(T, Operator, T) -> T,
        mut drop_value: impl FnMut(T),
    ) -> Result<T> {
        enum Work<E> {
            Visit(Box<E>),
            Combine(Operator),
        }

        let Self::Binary { left, op, right } = self else {
            return leaf(self);
        };
        let mut pending = vec![Work::Combine(op), Work::Visit(right), Work::Visit(left)];
        let mut values = Vec::new();
        while let Some(work) = pending.pop() {
            match work {
                Work::Visit(expr) => match *expr {
                    Self::Binary { left, op, right } => {
                        pending.push(Work::Combine(op));
                        pending.push(Work::Visit(right));
                        pending.push(Work::Visit(left));
                    }
                    expr => match leaf(expr) {
                        Ok(value) => values.push(value),
                        Err(err) => {
                            for work in pending {
                                if let Work::Visit(expr) = work {
                                    expr.drop_binary_tree();
                                }
                            }
                            for value in values {
                                drop_value(value);
                            }
                            return Err(err);
                        }
                    },
                },
                Work::Combine(op) => {
                    let right = values.pop().expect("binary right operand");
                    let left = values.pop().expect("binary left operand");
                    values.push(combine(left, op, right));
                }
            }
        }
        Ok(values.pop().expect("binary expression"))
    }

    /// Visit immediate structured children in order, stopping at the first error.
    ///
    /// Aggregate arguments precede the filter and ordering expressions; navigation
    /// visits the value, offset, then default. Importer-native `InputExpr` is opaque.
    pub fn try_for_each_child<'a>(
        &'a self,
        mut visit: impl FnMut(&'a Self) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::InputExpr(_)
            | Self::InputColumn(_)
            | Self::PatternField(_)
            | Self::Metadata(_)
            | Self::Literal(_) => {}
            Self::Navigation(navigation) => match navigation {
                MatchNavigation::First { expr, offset }
                | MatchNavigation::Last { expr, offset } => {
                    visit(expr)?;
                    if let Some(offset) = offset {
                        visit(offset)?;
                    }
                }
                MatchNavigation::Prev {
                    expr,
                    offset,
                    default,
                }
                | MatchNavigation::Next {
                    expr,
                    offset,
                    default,
                } => {
                    visit(expr)?;
                    if let Some(offset) = offset {
                        visit(offset)?;
                    }
                    if let Some(default) = default {
                        visit(default)?;
                    }
                }
            },
            Self::Aggregate(aggregate) => {
                for arg in &aggregate.args {
                    visit(arg)?;
                }
                if let Some(filter) = &aggregate.filter {
                    visit(filter)?;
                }
                for sort in &aggregate.order_by {
                    visit(&sort.expr)?;
                }
            }
            Self::Alias { expr, .. }
            | Self::Unary { expr, .. }
            | Self::Predicate { expr, .. }
            | Self::Cast { expr, .. } => visit(expr)?,
            Self::ScalarFunction { args, .. } => {
                for arg in args {
                    visit(arg)?;
                }
            }
            Self::Binary { left, right, .. } => {
                visit(left)?;
                visit(right)?;
            }
            Self::Like { expr, pattern, .. } => {
                visit(expr)?;
                visit(pattern)?;
            }
            Self::Case {
                expr,
                when_then,
                else_expr,
            } => {
                if let Some(expr) = expr {
                    visit(expr)?;
                }
                for (when, then) in when_then {
                    visit(when)?;
                    visit(then)?;
                }
                if let Some(else_expr) = else_expr {
                    visit(else_expr)?;
                }
            }
            Self::Between {
                expr, low, high, ..
            } => {
                visit(expr)?;
                visit(low)?;
                visit(high)?;
            }
            Self::InList { expr, list, .. } => {
                visit(expr)?;
                for item in list {
                    visit(item)?;
                }
            }
        }
        Ok(())
    }

    /// Convert all format-specific leaves while preserving the expression tree.
    /// Binary trees use an explicit stack and visit operands in
    /// source order, without a recursive mapping frame per binary operator.
    pub fn try_map_adapter_parts<BoundInput, BoundColumn, BoundPattern, BoundCast>(
        self,
        map_input: &mut impl FnMut(Input) -> Result<BoundInput>,
        map_column: &mut impl FnMut(InputColumn) -> Result<BoundColumn>,
        map_pattern: &mut impl FnMut(PatternField) -> Result<BoundPattern>,
        map_cast: &mut impl FnMut(CastType) -> Result<BoundCast>,
    ) -> Result<MatchExpr<BoundInput, BoundColumn, BoundPattern, BoundCast>> {
        self.try_map_parts_with(
            &mut |_| Ok(()),
            map_input,
            map_column,
            map_pattern,
            map_cast,
            &mut |_| {},
        )
    }

    /// Convert all format-specific leaves while preserving the expression tree,
    /// running `before_node` on each nonbinary node before mapping its children
    /// and `after_aggregate` once an aggregate's arguments and sort keys are bound.
    ///
    /// If `before_node` or a child mapper fails, unvisited and partially mapped
    /// subtrees are torn down iteratively via [`Self::drop_binary_tree`].
    pub(crate) fn try_map_parts_with<BoundInput, BoundColumn, BoundPattern, BoundCast>(
        self,
        before_node: &mut impl FnMut(&mut Self) -> Result<()>,
        map_input: &mut impl FnMut(Input) -> Result<BoundInput>,
        map_column: &mut impl FnMut(InputColumn) -> Result<BoundColumn>,
        map_pattern: &mut impl FnMut(PatternField) -> Result<BoundPattern>,
        map_cast: &mut impl FnMut(CastType) -> Result<BoundCast>,
        after_aggregate: &mut impl FnMut(
            &mut MatchAggregateCall<BoundInput, BoundColumn, BoundPattern, BoundCast>,
        ),
    ) -> Result<MatchExpr<BoundInput, BoundColumn, BoundPattern, BoundCast>> {
        self.try_fold_binary(
            |expr| {
                expr.try_map_node_with(
                    before_node,
                    map_input,
                    map_column,
                    map_pattern,
                    map_cast,
                    after_aggregate,
                )
            },
            |left, op, right| MatchExpr::Binary {
                left: Box::new(left),
                op,
                right: Box::new(right),
            },
            MatchExpr::drop_binary_tree,
        )
    }

    /// Tear down all structured children iteratively, including binary chains
    /// nested inside nonbinary operands. Importer-native leaves remain opaque.
    pub(crate) fn drop_binary_tree(self) {
        let mut pending = vec![self];
        while let Some(expr) = pending.pop() {
            match expr {
                Self::InputExpr(_)
                | Self::InputColumn(_)
                | Self::PatternField(_)
                | Self::Metadata(_)
                | Self::Literal(_) => {}
                Self::Binary { left, right, .. } => {
                    pending.push(*left);
                    pending.push(*right);
                }
                Self::Navigation(nav) => match nav {
                    MatchNavigation::First { expr, offset }
                    | MatchNavigation::Last { expr, offset } => {
                        pending.push(*expr);
                        pending.extend(offset.map(|expr| *expr));
                    }
                    MatchNavigation::Prev {
                        expr,
                        offset,
                        default,
                    }
                    | MatchNavigation::Next {
                        expr,
                        offset,
                        default,
                    } => {
                        pending.push(*expr);
                        pending.extend(offset.map(|expr| *expr));
                        pending.extend(default.map(|expr| *expr));
                    }
                },
                Self::Aggregate(aggregate) => {
                    pending.extend(aggregate.args);
                    pending.extend(aggregate.filter.map(|expr| *expr));
                    pending.extend(aggregate.order_by.into_iter().map(|sort| *sort.expr));
                }
                Self::Alias { expr, .. }
                | Self::Unary { expr, .. }
                | Self::Predicate { expr, .. }
                | Self::Cast { expr, .. } => pending.push(*expr),
                Self::ScalarFunction { args, .. } => pending.extend(args),
                Self::Like { expr, pattern, .. } => {
                    pending.push(*expr);
                    pending.push(*pattern);
                }
                Self::Case {
                    expr,
                    when_then,
                    else_expr,
                } => {
                    pending.extend(expr.map(|expr| *expr));
                    pending.extend(
                        when_then.into_iter().flat_map(|(when, then)| [when, then]),
                    );
                    pending.extend(else_expr.map(|expr| *expr));
                }
                Self::Between {
                    expr, low, high, ..
                } => {
                    pending.push(*expr);
                    pending.push(*low);
                    pending.push(*high);
                }
                Self::InList { expr, list, .. } => {
                    pending.push(*expr);
                    pending.extend(list);
                }
            }
        }
    }

    fn try_map_node_with<BoundInput, BoundColumn, BoundPattern, BoundCast>(
        self,
        before_node: &mut impl FnMut(&mut Self) -> Result<()>,
        map_input: &mut impl FnMut(Input) -> Result<BoundInput>,
        map_column: &mut impl FnMut(InputColumn) -> Result<BoundColumn>,
        map_pattern: &mut impl FnMut(PatternField) -> Result<BoundPattern>,
        map_cast: &mut impl FnMut(CastType) -> Result<BoundCast>,
        after_aggregate: &mut impl FnMut(
            &mut MatchAggregateCall<BoundInput, BoundColumn, BoundPattern, BoundCast>,
        ),
    ) -> Result<MatchExpr<BoundInput, BoundColumn, BoundPattern, BoundCast>> {
        let mut expr = ExprDropGuard::new(self);
        before_node(expr.as_mut())?;
        let expr = expr.into_inner();
        let mut map_child = |child: Self| {
            child.try_map_parts_with(
                before_node,
                map_input,
                map_column,
                map_pattern,
                map_cast,
                after_aggregate,
            )
        };
        Ok(match expr {
            Self::InputExpr(expr) => MatchExpr::InputExpr(map_input(expr)?),
            Self::InputColumn(column) => MatchExpr::InputColumn(map_column(column)?),
            Self::PatternField(field) => MatchExpr::PatternField(map_pattern(field)?),
            Self::Metadata(metadata) => MatchExpr::Metadata(metadata),
            Self::Navigation(navigation) => {
                enum NavKind {
                    First,
                    Last,
                    Prev,
                    Next,
                }
                let (kind, expr, offset, default) = match navigation {
                    MatchNavigation::First { expr, offset } => {
                        (NavKind::First, expr, offset, None)
                    }
                    MatchNavigation::Last { expr, offset } => {
                        (NavKind::Last, expr, offset, None)
                    }
                    MatchNavigation::Prev {
                        expr,
                        offset,
                        default,
                    } => (NavKind::Prev, expr, offset, default),
                    MatchNavigation::Next {
                        expr,
                        offset,
                        default,
                    } => (NavKind::Next, expr, offset, default),
                };
                let has_offset = offset.is_some();
                let children = std::iter::once(*expr)
                    .chain(offset.map(|expr| *expr))
                    .chain(default.map(|expr| *expr))
                    .collect();
                let mut children =
                    SourceChildren(children).try_map(map_child)?.into_iter();
                let expr = Box::new(children.next().expect("navigation value"));
                let offset = has_offset
                    .then(|| Box::new(children.next().expect("navigation offset")));
                let default = children.next().map(Box::new);
                MatchExpr::Navigation(match kind {
                    NavKind::First => MatchNavigation::First { expr, offset },
                    NavKind::Last => MatchNavigation::Last { expr, offset },
                    NavKind::Prev => MatchNavigation::Prev {
                        expr,
                        offset,
                        default,
                    },
                    NavKind::Next => MatchNavigation::Next {
                        expr,
                        offset,
                        default,
                    },
                })
            }
            Self::Aggregate(aggregate) => {
                let arg_count = aggregate.args.len();
                let has_filter = aggregate.filter.is_some();
                let (order_exprs, order_options): (Vec<_>, Vec<_>) = aggregate
                    .order_by
                    .into_iter()
                    .map(|sort| (*sort.expr, (sort.asc, sort.nulls_first)))
                    .unzip();
                let children = aggregate
                    .args
                    .into_iter()
                    .chain(aggregate.filter.map(|expr| *expr))
                    .chain(order_exprs)
                    .collect();
                let mut children =
                    SourceChildren(children).try_map(map_child)?.into_iter();
                let mut call = MatchAggregateCall {
                    name: aggregate.name,
                    args: children.by_ref().take(arg_count).collect(),
                    distinct: aggregate.distinct,
                    filter: has_filter
                        .then(|| Box::new(children.next().expect("aggregate filter"))),
                    order_by: children
                        .zip(order_options)
                        .map(|(expr, (asc, nulls_first))| MatchExprSort {
                            expr: Box::new(expr),
                            asc,
                            nulls_first,
                        })
                        .collect(),
                    null_treatment: aggregate.null_treatment,
                    wildcard_symbol: aggregate.wildcard_symbol,
                };
                after_aggregate(&mut call);
                MatchExpr::Aggregate(call)
            }
            Self::Alias { expr, name } => MatchExpr::Alias {
                expr: Box::new(map_child(*expr)?),
                name,
            },
            Self::ScalarFunction { name, args } => MatchExpr::ScalarFunction {
                name,
                args: SourceChildren(args).try_map(map_child)?,
            },
            Self::Unary { op, expr } => MatchExpr::Unary {
                op,
                expr: Box::new(map_child(*expr)?),
            },
            Self::Binary { .. } => unreachable!("binary operators use the work stack"),
            Self::Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive,
                similar,
            } => {
                let mut children = SourceChildren(vec![*expr, *pattern])
                    .try_map(map_child)?
                    .into_iter();
                MatchExpr::Like {
                    negated,
                    expr: Box::new(children.next().expect("LIKE operand")),
                    pattern: Box::new(children.next().expect("LIKE pattern")),
                    escape_char,
                    case_insensitive,
                    similar,
                }
            }
            Self::Case {
                expr,
                when_then,
                else_expr,
            } => {
                let has_expr = expr.is_some();
                let pairs = when_then.len();
                let children = expr
                    .into_iter()
                    .map(|expr| *expr)
                    .chain(when_then.into_iter().flat_map(|(when, then)| [when, then]))
                    .chain(else_expr.map(|expr| *expr))
                    .collect();
                let mut children =
                    SourceChildren(children).try_map(map_child)?.into_iter();
                MatchExpr::Case {
                    expr: has_expr
                        .then(|| Box::new(children.next().expect("CASE operand"))),
                    when_then: (0..pairs)
                        .map(|_| {
                            (
                                children.next().expect("CASE condition"),
                                children.next().expect("CASE result"),
                            )
                        })
                        .collect(),
                    else_expr: children.next().map(Box::new),
                }
            }
            Self::Predicate { kind, expr } => MatchExpr::Predicate {
                kind,
                expr: Box::new(map_child(*expr)?),
            },
            Self::Between {
                expr,
                negated,
                low,
                high,
            } => {
                let mut children = SourceChildren(vec![*expr, *low, *high])
                    .try_map(map_child)?
                    .into_iter();
                MatchExpr::Between {
                    expr: Box::new(children.next().expect("BETWEEN operand")),
                    negated,
                    low: Box::new(children.next().expect("BETWEEN low")),
                    high: Box::new(children.next().expect("BETWEEN high")),
                }
            }
            Self::InList {
                expr,
                list,
                negated,
            } => {
                let children = std::iter::once(*expr).chain(list).collect();
                let mut children =
                    SourceChildren(children).try_map(map_child)?.into_iter();
                MatchExpr::InList {
                    expr: Box::new(children.next().expect("IN operand")),
                    list: children.collect(),
                    negated,
                }
            }
            Self::Cast { expr, data_type } => {
                let mapped = ExprDropGuard::new(map_child(*expr)?);
                // Keep the completed operand guarded if mapping the target fails.
                let data_type = map_cast(data_type)?;
                MatchExpr::Cast {
                    expr: Box::new(mapped.into_inner()),
                    data_type,
                }
            }
            Self::Literal(value) => MatchExpr::Literal(value),
        })
    }
}

impl From<Expr> for BoundMatchExpr {
    fn from(value: Expr) -> Self {
        Self::InputExpr(value)
    }
}

impl From<&str> for BoundMatchExpr {
    fn from(value: &str) -> Self {
        Self::InputColumn(Column::from_name(value))
    }
}

impl From<String> for BoundMatchExpr {
    fn from(value: String) -> Self {
        Self::InputColumn(Column::from_name(value))
    }
}

impl fmt::Display for MatchPatternFieldRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.symbol, self.column)
    }
}

impl fmt::Display for MatchMetadataFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Classifier => "CLASSIFIER",
            Self::MatchNumber => "MATCH_NUMBER",
            Self::MatchSequenceNumber => "MATCH_SEQUENCE_NUMBER",
            Self::Excluded => "EXCLUDED",
        })
    }
}

impl fmt::Display for MatchPredicateKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::IsNull => "IS NULL",
            Self::IsNotNull => "IS NOT NULL",
            Self::IsTrue => "IS TRUE",
            Self::IsFalse => "IS FALSE",
            Self::IsUnknown => "IS UNKNOWN",
            Self::IsNotTrue => "IS NOT TRUE",
            Self::IsNotFalse => "IS NOT FALSE",
            Self::IsNotUnknown => "IS NOT UNKNOWN",
        })
    }
}

impl fmt::Display for MatchUnaryOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Not => "NOT",
            Self::Minus => "-",
            Self::Plus => "+",
        })
    }
}

impl<Input, InputColumn, PatternField, CastType> fmt::Display
    for MatchExpr<Input, InputColumn, PatternField, CastType>
where
    Input: fmt::Display,
    InputColumn: fmt::Display,
    PatternField: fmt::Display,
    CastType: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputExpr(expr) => write!(f, "{expr}"),
            Self::InputColumn(column) => write!(f, "{column}"),
            Self::PatternField(field) => write!(f, "{field}"),
            Self::Literal(value) => write!(f, "{value}"),
            Self::Metadata(metadata) => write!(f, "{metadata}()"),
            Self::Navigation(navigation) => write!(f, "{navigation}"),
            Self::Aggregate(aggregate) => write!(f, "{aggregate}"),
            Self::Alias { expr, name } => write!(f, "{expr} AS {name}"),
            Self::ScalarFunction { name, args } => {
                let name = if name == crate::planning::BUILTIN_SUBSTRING_NAME {
                    "substr"
                } else {
                    name
                };
                write!(f, "{}(", name.to_ascii_uppercase())?;
                write_joined(f, args)?;
                write!(f, ")")
            }
            // NOT binds less tightly than postfix predicates such as IS TRUE.
            // Group it so a parent predicate tests the result of the negation.
            Self::Unary {
                op: MatchUnaryOperator::Not,
                expr,
            } => write!(f, "(NOT {expr})"),
            Self::Unary { op, expr } => write!(f, "{op} {expr}"),
            Self::Binary { left, op, right } => write!(f, "({left} {op} {right})"),
            Self::Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive,
                similar,
            } => {
                let operator = if *similar {
                    "SIMILAR TO"
                } else if *case_insensitive {
                    "ILIKE"
                } else {
                    "LIKE"
                };
                write!(
                    f,
                    "{expr} {}{operator} {pattern}",
                    if *negated { "NOT " } else { "" }
                )?;
                if let Some(escape_char) = escape_char {
                    write!(
                        f,
                        " ESCAPE '{}'",
                        escape_char.to_string().replace('\'', "''")
                    )?;
                }
                Ok(())
            }
            Self::Case {
                expr,
                when_then,
                else_expr,
            } => {
                write!(f, "CASE")?;
                if let Some(expr) = expr {
                    write!(f, " {expr}")?;
                }
                for (when, then) in when_then {
                    write!(f, " WHEN {when} THEN {then}")?;
                }
                if let Some(else_expr) = else_expr {
                    write!(f, " ELSE {else_expr}")?;
                }
                write!(f, " END")
            }
            Self::Predicate { kind, expr } => write!(f, "{expr} {kind}"),
            Self::Between {
                expr,
                negated,
                low,
                high,
            } => write!(
                f,
                "{expr} {}BETWEEN {low} AND {high}",
                if *negated { "NOT " } else { "" }
            ),
            Self::InList {
                expr,
                list,
                negated,
            } => {
                write!(f, "{expr} {}IN (", if *negated { "NOT " } else { "" })?;
                write_joined(f, list)?;
                write!(f, ")")
            }
            Self::Cast { expr, data_type } => write!(f, "CAST({expr} AS {data_type})"),
        }
    }
}

impl<Input, InputColumn, PatternField, CastType> fmt::Display
    for MatchNavigation<Input, InputColumn, PatternField, CastType>
where
    Input: fmt::Display,
    InputColumn: fmt::Display,
    PatternField: fmt::Display,
    CastType: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, expr, offset, default) = match self {
            Self::First { expr, offset } => ("FIRST", expr, offset.as_ref(), None),
            Self::Last { expr, offset } => ("LAST", expr, offset.as_ref(), None),
            Self::Prev {
                expr,
                offset,
                default,
            } => ("PREV", expr, offset.as_ref(), default.as_ref()),
            Self::Next {
                expr,
                offset,
                default,
            } => ("NEXT", expr, offset.as_ref(), default.as_ref()),
        };
        write!(f, "{name}({expr}")?;
        if let Some(offset) = offset {
            write!(f, ", {offset}")?;
        } else if default.is_some() {
            write!(f, ", 1")?;
        }
        if let Some(default) = default {
            write!(f, ", {default}")?;
        }
        write!(f, ")")
    }
}

impl<Input, InputColumn, PatternField, CastType> fmt::Display
    for MatchAggregateCall<Input, InputColumn, PatternField, CastType>
where
    Input: fmt::Display,
    InputColumn: fmt::Display,
    PatternField: fmt::Display,
    CastType: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.name.to_ascii_uppercase())?;
        if self.distinct {
            write!(f, "DISTINCT ")?;
        }
        if let Some(symbol) = &self.wildcard_symbol {
            write!(f, "{symbol}.*")?;
        } else if self.args.is_empty() && self.name.eq_ignore_ascii_case("count") {
            write!(f, "*")?;
        } else {
            write_joined(f, &self.args)?;
        }
        if !self.order_by.is_empty() {
            write!(f, " ORDER BY ")?;
            write_joined(f, &self.order_by)?;
        }
        if let Some(null_treatment) = self.null_treatment {
            write!(f, " {null_treatment}")?;
        }
        write!(f, ")")?;
        if let Some(filter) = &self.filter {
            write!(f, " FILTER (WHERE {filter})")?;
        }
        Ok(())
    }
}

impl<Input, InputColumn, PatternField, CastType> fmt::Display
    for MatchExprSort<Input, InputColumn, PatternField, CastType>
where
    Input: fmt::Display,
    InputColumn: fmt::Display,
    PatternField: fmt::Display,
    CastType: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {} {}",
            self.expr,
            if self.asc { "ASC" } else { "DESC" },
            if self.nulls_first {
                "NULLS FIRST"
            } else {
                "NULLS LAST"
            }
        )
    }
}

fn write_joined<T: fmt::Display>(f: &mut fmt::Formatter<'_>, items: &[T]) -> fmt::Result {
    let mut first = true;
    for item in items {
        if !first {
            write!(f, ", ")?;
        }
        first = false;
        write!(f, "{item}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_aggregate_display_uses_wildcard_only_for_count() {
        for (name, expected) in [("f", "F()"), ("CoUnT", "COUNT(*)")] {
            let call = MatchAggregateCall::<&str, &str, &str, &str> {
                name: name.to_string(),
                args: vec![],
                distinct: false,
                filter: None,
                order_by: vec![],
                null_treatment: None,
                wildcard_symbol: None,
            };
            assert_eq!(call.to_string(), expected);
        }
    }

    #[test]
    fn navigation_display_preserves_argument_positions() {
        let input =
            |value| Box::new(MatchExpr::<&str, &str, &str, &str>::InputExpr(value));
        for (offset, default, prev, next) in [
            (None, Some("7"), "PREV(x, 1, 7)", "NEXT(x, 1, 7)"),
            (Some("2"), Some("7"), "PREV(x, 2, 7)", "NEXT(x, 2, 7)"),
            (None, None, "PREV(x)", "NEXT(x)"),
        ] {
            assert_eq!(
                MatchNavigation::Prev {
                    expr: input("x"),
                    offset: offset.map(input),
                    default: default.map(input),
                }
                .to_string(),
                prev
            );
            assert_eq!(
                MatchNavigation::Next {
                    expr: input("x"),
                    offset: offset.map(input),
                    default: default.map(input),
                }
                .to_string(),
                next
            );
        }
        for (offset, first, last) in [
            (None, "FIRST(x)", "LAST(x)"),
            (Some("2"), "FIRST(x, 2)", "LAST(x, 2)"),
        ] {
            assert_eq!(
                MatchNavigation::First {
                    expr: input("x"),
                    offset: offset.map(input),
                }
                .to_string(),
                first
            );
            assert_eq!(
                MatchNavigation::Last {
                    expr: input("x"),
                    offset: offset.map(input),
                }
                .to_string(),
                last
            );
        }
    }
}
