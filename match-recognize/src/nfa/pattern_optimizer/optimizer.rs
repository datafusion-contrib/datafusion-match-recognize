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

//! Pattern normalization from structural and caller-provided semantic facts.
//!
//! [`PatternOptimizer`] removes structural identities and impossible anchors,
//! simplifies quantifiers, and can use complete-scope symbol status to prune
//! impossible branches. Disjointness and implication facts enable additional
//! rewrites only where they preserve match selection and preference, including
//! safe possessive promotion.
//!
//! Each [`PatternOptimizer::optimize`] call is independent. It memoizes facts
//! only for its immutable normalized root and computes temporary nodes fresh.
//! It returns a public [`NormalizedPattern`] outcome;
//! mutable compiler state is not retained between calls.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::core::{NormalizedPattern, Pattern, PatternStructuralInfo, Symbol};

use crate::nfa::pattern_optimizer::symbol_runs::{
    normalize_symbol_and_anchor_runs, normalize_symbol_runs,
};
use crate::nfa::pattern_optimizer::types::{RowsConsumed, SymbolStatus};

/// Normalize a pattern using structural facts and optional symbol evidence.
///
/// Enabling status-based pruning requires evidence for the complete represented
/// input scope. Disjointness and implication relationships have their more
/// specific contracts on the corresponding builder methods.
///
/// # Example
///
/// ```text
/// use std::collections::HashMap;
/// use crate::core::{NormalizedPattern, Pattern, Symbol};
/// use crate::nfa::{PatternOptimizer, SymbolStatus};
///
/// let mut status = HashMap::new();
/// status.insert("B".to_string(), SymbolStatus::False);
///
/// let optimizer = PatternOptimizer::new(&status).with_allow_pruning(true);
/// let pattern = Pattern::Symbol(Symbol::Named("B".to_string()));
/// let result = optimizer.optimize(&pattern);
/// assert!(matches!(result, NormalizedPattern::Never));
/// ```
pub struct PatternOptimizer<'a> {
    pub(crate) symbol_status: &'a HashMap<String, SymbolStatus>,
    pub(crate) normalized_symbol_status: HashMap<String, SymbolStatus>,
    /// Set of symbol pairs that are known to be mutually exclusive.
    pub(crate) normalized_disjoint_pairs: Option<HashSet<(String, String)>>,
    /// Set of symbol pairs (A, B) where A implies B (A is a subset of B).
    pub(crate) normalized_implies_pairs: Option<HashSet<(String, String)>>,
    /// Whether to allow pruning parts of the pattern that are known to never match.
    /// Should only be true if symbol_status represents the entire partition.
    pub(crate) allow_pruning: bool,
    /// Shared memoized facts owned by one optimization session.
    pub(crate) pattern_facts: PatternFacts,
}

/// Structural facts derived from a pattern.
#[derive(Debug, Clone)]
pub(crate) struct PatternFact {
    pub(crate) leading_symbols: Vec<String>,
    pub(crate) structural_info: PatternStructuralInfo,
    // Every viable path tests these anchors. Unlike output-position flags,
    // these constraints also apply to excluded anchors and required repeats.
    pub(crate) mandatory_start_anchor: bool,
    pub(crate) mandatory_end_anchor: bool,
    pub(crate) impossible_anchor: Option<String>,
}

#[derive(Default)]
pub(crate) struct PatternFacts {
    /// Only live nodes of the immutable optimization root may enter this map.
    /// Integer addresses preserve the optimizer's existing `Send` behavior.
    pub(crate) cache: RefCell<HashMap<usize, PatternFact>>,
}

impl PatternFacts {
    pub(crate) fn clear(&self) {
        self.cache.borrow_mut().clear();
    }

    /// Index `root` before optimization. It must stay alive, unmoved and
    /// unchanged until `clear()`, so no temporary can occupy a cached address.
    pub(crate) fn index_root(&self, root: &Pattern) {
        self.clear();
        self.index_node(root);
    }

    fn index_node(&self, pattern: &Pattern) {
        match pattern {
            Pattern::Concat(children) | Pattern::Alternation(children) => {
                children.iter().for_each(|child| self.index_node(child));
            }
            Pattern::Group(inner) | Pattern::Repetition(inner, _) => {
                self.index_node(inner);
            }
            Pattern::Symbol(_) | Pattern::Exclude(_) | Pattern::Permute(_) => {}
        }
        let fact = self.compute_fact(pattern);
        self.cache
            .borrow_mut()
            .insert(std::ptr::from_ref(pattern) as usize, fact);
    }

    /// Reuse root facts; compute every other node without retaining its address.
    pub(crate) fn fact(&self, pattern: &Pattern) -> PatternFact {
        let key = std::ptr::from_ref(pattern) as usize;
        if let Some(cached) = self.cache.borrow().get(&key) {
            return cached.clone();
        }
        self.compute_fact(pattern)
    }

    fn child_facts<'a>(
        &self,
        patterns: impl IntoIterator<Item = &'a Pattern>,
    ) -> Vec<PatternFact> {
        patterns
            .into_iter()
            .map(|pattern| self.fact(pattern))
            .collect()
    }

    fn collect_leading_symbols(
        child_facts: &[PatternFact],
        stop_after_required_child: bool,
    ) -> Vec<String> {
        let mut leading_symbols = Vec::new();
        for fact in child_facts {
            leading_symbols.extend(fact.leading_symbols.iter().cloned());
            if stop_after_required_child && !fact.structural_info.can_match_empty() {
                break;
            }
        }
        leading_symbols
    }

    fn impossible_alternation_reason(child_facts: &[PatternFact]) -> Option<String> {
        let (first, rest) = child_facts.split_first()?;
        let reason = first.impossible_anchor.as_ref()?;
        rest.iter()
            .all(|fact| fact.impossible_anchor.is_some())
            .then(|| reason.clone())
    }

    fn compute_fact(&self, pattern: &Pattern) -> PatternFact {
        match pattern {
            Pattern::Symbol(symbol) | Pattern::Exclude(symbol) => PatternFact {
                leading_symbols: match symbol {
                    Symbol::Named(name) => vec![name.clone()],
                    Symbol::Start | Symbol::End => Vec::new(),
                },
                structural_info: pattern.structural_info(),
                mandatory_start_anchor: matches!(symbol, Symbol::Start),
                mandatory_end_anchor: matches!(symbol, Symbol::End),
                impossible_anchor: None,
            },
            Pattern::Permute(symbols) => PatternFact {
                leading_symbols: symbols
                    .iter()
                    .filter_map(|symbol| match symbol {
                        Symbol::Named(name) => Some(name.clone()),
                        Symbol::Start | Symbol::End => None,
                    })
                    .collect(),
                structural_info: PatternStructuralInfo::for_permute(symbols),
                mandatory_start_anchor: symbols.contains(&Symbol::Start),
                mandatory_end_anchor: symbols.contains(&Symbol::End),
                impossible_anchor: None,
            },
            Pattern::Concat(parts) => self.compute_concat_fact(parts),
            Pattern::Group(inner) => self.fact(inner),
            Pattern::Alternation(patterns) => {
                let child_facts = self.child_facts(patterns.iter());
                let child_info = child_facts
                    .iter()
                    .map(|fact| fact.structural_info)
                    .collect::<Vec<_>>();
                let leading_symbols = Self::collect_leading_symbols(&child_facts, false);
                let impossible_anchor = Self::impossible_alternation_reason(&child_facts);
                // An impossible arm cannot provide an anchor-free bypass.
                // Keep the empty set non-mandatory rather than relying on a
                // vacuous all() result for an already impossible alternation.
                let mut viable = child_facts
                    .iter()
                    .filter(|fact| fact.impossible_anchor.is_none())
                    .peekable();
                let has_viable = viable.peek().is_some();
                let mandatory_start_anchor =
                    has_viable && viable.clone().all(|fact| fact.mandatory_start_anchor);
                let mandatory_end_anchor =
                    has_viable && viable.all(|fact| fact.mandatory_end_anchor);

                PatternFact {
                    leading_symbols,
                    structural_info: PatternStructuralInfo::from_alternation_children(
                        &child_info,
                    ),
                    mandatory_start_anchor,
                    mandatory_end_anchor,
                    impossible_anchor,
                }
            }
            Pattern::Repetition(inner, quantifier) => {
                let inner_fact = self.fact(inner);
                let required = quantifier.min_repetitions() > 0;
                let impossible_anchor = if !required {
                    None
                } else if inner_fact.impossible_anchor.is_some() {
                    inner_fact.impossible_anchor
                } else if quantifier.min_repetitions() >= 2
                    && inner_fact.structural_info.min_match_rows() > 0
                    && (inner_fact.mandatory_start_anchor
                        || inner_fact.mandatory_end_anchor)
                {
                    Some(
                        "Required repetitions consume rows between mandatory partition anchors"
                            .to_string(),
                    )
                } else {
                    None
                };
                PatternFact {
                    leading_symbols: inner_fact.leading_symbols,
                    structural_info: PatternStructuralInfo::from_repetition_child(
                        inner_fact.structural_info,
                        quantifier,
                    ),
                    mandatory_start_anchor: required && inner_fact.mandatory_start_anchor,
                    mandatory_end_anchor: required && inner_fact.mandatory_end_anchor,
                    impossible_anchor,
                }
            }
        }
    }

    fn compute_concat_fact(&self, parts: &[Pattern]) -> PatternFact {
        let child_facts = self.child_facts(parts.iter());
        let leading_symbols = Self::collect_leading_symbols(&child_facts, true);
        let child_info = child_facts
            .iter()
            .map(|fact| fact.structural_info)
            .collect::<Vec<_>>();

        let impossible_anchor = analyze_concat_anchors(&child_facts, &child_info);

        PatternFact {
            leading_symbols,
            structural_info: PatternStructuralInfo::from_concat_children(&child_info),
            mandatory_start_anchor: child_facts
                .iter()
                .any(|fact| fact.mandatory_start_anchor),
            mandatory_end_anchor: child_facts
                .iter()
                .any(|fact| fact.mandatory_end_anchor),
            impossible_anchor,
        }
    }
}

fn analyze_concat_anchors(
    child_facts: &[PatternFact],
    child_info: &[PatternStructuralInfo],
) -> Option<String> {
    let mut rows_consumed = RowsConsumed::Zero;
    let mut suffix_requires_rows = vec![false; child_facts.len()];
    let mut required_after = false;
    for idx in (0..child_facts.len()).rev() {
        suffix_requires_rows[idx] = required_after;
        required_after |= child_info[idx].min_match_rows() > 0;
    }

    for (idx, fact) in child_facts.iter().enumerate() {
        if let Some(reason) = &fact.impossible_anchor {
            return Some(reason.clone());
        }
        if fact.mandatory_start_anchor && !rows_consumed.could_be_zero() {
            return Some(format!(
                "Mandatory start anchor (^) in child {idx} but one or more rows already consumed"
            ));
        }
        if fact.mandatory_end_anchor && suffix_requires_rows[idx] {
            return Some(format!(
                "Mandatory end anchor ($) in child {idx} but one or more rows required after"
            ));
        }

        rows_consumed = rows_consumed.after(child_info[idx].min_match_rows());
    }

    None
}

impl<'a> PatternOptimizer<'a> {
    /// Create a new optimizer with the given symbol status map.
    pub fn new(symbol_status: &'a HashMap<String, SymbolStatus>) -> Self {
        let mut normalized_symbol_status = HashMap::with_capacity(symbol_status.len());
        for (name, status) in symbol_status {
            normalized_symbol_status
                .entry(name.to_ascii_lowercase())
                .or_insert(*status);
        }
        Self {
            symbol_status,
            normalized_symbol_status,
            normalized_disjoint_pairs: None,
            normalized_implies_pairs: None,
            allow_pruning: false,
            pattern_facts: PatternFacts::default(),
        }
    }

    /// Add disjointness information for possessive promotion.
    ///
    /// Disjoint symbol pairs indicate that the symbols never match the same row.
    /// This enables safe promotion of unbounded greedy quantifiers to possessive.
    pub fn with_disjoint_symbols(mut self, disjoint: &[(String, String)]) -> Self {
        self.normalized_disjoint_pairs = Some(
            disjoint
                .iter()
                .map(|(lhs, rhs)| normalize_unordered_pair(lhs, rhs))
                .collect(),
        );
        self
    }

    /// Add implication information for subset/superset pruning.
    ///
    /// An implication (A, B) means "A implies B" or "A is a subset of B".
    /// Any row matching A also matches B.
    /// The caller must also ensure that substituting the earlier symbol cannot
    /// change later matching decisions. Row-predicate implication alone is
    /// insufficient when later predicates distinguish labeled histories.
    pub fn with_implies_symbols(mut self, implies: &[(String, String)]) -> Self {
        self.normalized_implies_pairs = Some(
            implies
                .iter()
                .map(|(subset, superset)| {
                    (
                        normalize_symbol_name(subset),
                        normalize_symbol_name(superset),
                    )
                })
                .collect(),
        );
        self
    }

    /// Enable or disable pruning of impossible branches.
    ///
    /// When enabled, branches that are known to never match (based on symbol
    /// status) will be removed from the pattern. This should only be enabled
    /// when the symbol status represents the entire partition.
    pub fn with_allow_pruning(mut self, allow: bool) -> Self {
        self.allow_pruning = allow;
        self
    }

    /// Optimize a pattern and return its public normalized form.
    pub fn optimize(&self, pattern: &Pattern) -> NormalizedPattern {
        // Only this immutable normalized root owns memoized node addresses.
        let pattern = normalize_symbol_and_anchor_runs(pattern.clone());
        self.pattern_facts.index_root(&pattern);

        let result = self.optimize_with_context(&pattern, &[], true, RowsConsumed::Zero);

        // Release cached addresses before the root is dropped or the optimizer reused.
        self.pattern_facts.clear();

        // Duplicate removal or complete-scope pruning can expose a named-symbol
        // run. This pass uses no cached facts and preserves the anchors left by
        // optimization.
        match result {
            NormalizedPattern::Ast(pattern) => match normalize_symbol_runs(pattern) {
                Pattern::Concat(parts) if parts.is_empty() => NormalizedPattern::Epsilon,
                pattern => NormalizedPattern::Ast(pattern),
            },
            other => other,
        }
    }

    /// Optimize with the following symbols and any proven consuming prefix.
    pub(super) fn optimize_with_context(
        &self,
        pattern: &Pattern,
        following_symbols: &[String],
        suffix_can_match_empty: bool,
        rows_before: RowsConsumed,
    ) -> NormalizedPattern {
        if !rows_before.could_be_zero()
            && matches!(
                pattern,
                Pattern::Symbol(Symbol::Start) | Pattern::Exclude(Symbol::Start)
            )
        {
            log::debug!("Start anchor cannot match after a required consuming prefix");
            return NormalizedPattern::Never;
        }

        // Structural anchor impossibilities do not depend on input data or the
        // caller's pruning setting.
        let fact = self.pattern_facts.fact(pattern);
        if let Some(reason) = fact.impossible_anchor {
            log::debug!("Structurally impossible anchor detected: {reason}");
            return NormalizedPattern::Never;
        }

        let result = match pattern {
            Pattern::Symbol(sym) => self.optimize_symbol(sym, Pattern::Symbol),
            Pattern::Exclude(sym) => self.optimize_symbol(sym, Pattern::Exclude),
            Pattern::Permute(syms) => self.optimize_permute(syms),
            Pattern::Concat(pats) => self.optimize_concat(
                pats,
                following_symbols,
                suffix_can_match_empty,
                rows_before,
                fact.structural_info.has_anchors(),
            ),
            Pattern::Group(_) => {
                unreachable!("normalize_symbol_runs strips Pattern::Group")
            }
            Pattern::Alternation(pats) => self.optimize_alternation(
                pats,
                following_symbols,
                suffix_can_match_empty,
                rows_before,
            ),
            Pattern::Repetition(pat, quant) => self.optimize_repetition(
                pat.as_ref(),
                quant,
                following_symbols,
                suffix_can_match_empty,
                rows_before,
            ),
        };

        // Child pruning can reveal mandatory anchors in every wrapper, such
        // as A (^|B) or (^ A|B){2} after removing B. Recheck changed anchored
        // trees only; ordinary unanchored patterns keep the indexed fast path.
        if fact.structural_info.has_anchors()
            && let NormalizedPattern::Ast(optimized) = &result
            && optimized != pattern
            && let Some(reason) = self.pattern_facts.fact(optimized).impossible_anchor
        {
            log::debug!(
                "Structurally impossible anchor exposed by optimization: {reason}"
            );
            return NormalizedPattern::Never;
        }
        result
    }
}

pub(crate) fn normalize_symbol_name(name: &str) -> String {
    name.to_ascii_lowercase()
}

pub(crate) fn normalize_unordered_pair(lhs: &str, rhs: &str) -> (String, String) {
    let lhs = normalize_symbol_name(lhs);
    let rhs = normalize_symbol_name(rhs);
    if lhs <= rhs { (lhs, rhs) } else { (rhs, lhs) }
}

impl<'a> PatternOptimizer<'a> {
    pub(crate) fn symbols_are_disjoint(&self, lhs: &str, rhs: &str) -> bool {
        self.normalized_disjoint_pairs
            .as_ref()
            .is_some_and(|pairs| pairs.contains(&normalize_unordered_pair(lhs, rhs)))
    }

    pub(crate) fn symbol_implies(&self, subset: &str, superset: &str) -> bool {
        self.normalized_implies_pairs.as_ref().is_some_and(|pairs| {
            let normalized_subset = normalize_symbol_name(subset);
            let normalized_superset = normalize_symbol_name(superset);
            pairs.contains(&(normalized_subset, normalized_superset))
        })
    }
}
