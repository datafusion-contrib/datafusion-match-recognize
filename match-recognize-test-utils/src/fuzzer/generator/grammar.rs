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

//! Pattern grammar, skip-strategy, and DEFINE-clause generation.

use super::rendering::sorted_unique_symbols;
use super::*;

fn has_repetition(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Repetition(..) => true,
        Pattern::Group(inner) => has_repetition(inner),
        Pattern::Concat(parts) | Pattern::Alternation(parts) => {
            parts.iter().any(has_repetition)
        }
        Pattern::Symbol(_) | Pattern::Exclude(_) | Pattern::Permute(_) => false,
    }
}

impl ElementInfo {
    fn new(
        pattern: Pattern,
        symbols: Vec<char>,
        mandatory: bool,
        safe_skip_candidate: bool,
    ) -> Self {
        Self {
            pattern,
            symbols,
            mandatory,
            safe_skip_candidate,
        }
    }
}

impl QueryGenerator {
    /// Generate a pattern with metadata.
    ///
    /// Exclusions are omitted when `allow_exclusions` is false, which is needed
    /// for rows-per-match variants that are incompatible with exclusions.
    pub fn generate_pattern(
        &mut self,
        allow_exclusions: bool,
    ) -> (String, PatternMetadata) {
        self.generate_pattern_with_options(allow_exclusions, true)
    }

    pub(super) fn generate_pattern_with_options(
        &mut self,
        allow_exclusions: bool,
        allow_empty_match: bool,
    ) -> (String, PatternMetadata) {
        let symbol_count = self.rng.random_range(3..=PATTERN_SYMBOLS.len());
        let symbols = &PATTERN_SYMBOLS[..symbol_count];
        let mut elements = Vec::new();

        if matches!(self.profile, FuzzProfile::PathHistoryHeavy) {
            return self.generate_path_history_pattern(symbols, allow_empty_match);
        }

        let anchor_probability = match self.profile {
            FuzzProfile::OptimizerHeavy => 0.28,
            _ => 0.16,
        };

        if self.rng.random_bool(anchor_probability) {
            elements.push(ElementInfo::new(
                Pattern::Symbol(Symbol::Start),
                Vec::new(),
                false,
                false,
            ));
        }

        let element_count = self.rng.random_range(2..=4);
        for _ in 0..element_count {
            elements.push(self.generate_pattern_element(symbols, allow_exclusions));
        }

        let empty_match_probability = match self.profile {
            FuzzProfile::EmptyHeavy => 0.85,
            FuzzProfile::MetadataHeavy => 0.0,
            _ => 0.14,
        };
        let make_empty_pattern =
            allow_empty_match && self.rng.random_bool(empty_match_probability);
        if make_empty_pattern {
            self.make_pattern_empty_match_capable(symbols, &mut elements);
        } else {
            self.ensure_pattern_has_two_symbols(symbols, &mut elements);
            self.ensure_pattern_has_mandatory_row(symbols, &mut elements);
        }

        // Keep this draw before profile-specific additions for seeded replay.
        let add_end_anchor = self.rng.random_bool(anchor_probability);

        if allow_exclusions
            && matches!(
                self.profile,
                FuzzProfile::ExclusionHeavy | FuzzProfile::MetadataHeavy
            )
            && !make_empty_pattern
            && !elements
                .iter()
                .any(|element| element.pattern.has_exclusions())
        {
            elements.push(self.exclusion_element(symbols));
        }
        if matches!(self.profile, FuzzProfile::OptimizerHeavy)
            && !elements
                .iter()
                .any(|element| has_repetition(&element.pattern))
        {
            let symbol = self.pick_symbol(symbols);
            elements.push(ElementInfo::new(
                Pattern::Repetition(
                    Box::new(named_pattern(symbol)),
                    RepetitionQuantifier::OneOrMore,
                ),
                vec![symbol],
                true,
                true,
            ));
        }
        if add_end_anchor {
            elements.push(ElementInfo::new(
                Pattern::Symbol(Symbol::End),
                Vec::new(),
                false,
                false,
            ));
        }
        self.finalize_pattern(elements)
    }

    pub(super) fn generate_path_history_pattern(
        &mut self,
        symbols: &[char],
        allow_empty_match: bool,
    ) -> (String, PatternMetadata) {
        let first = symbols[0];
        let second = symbols[1];
        let third = symbols[2.min(symbols.len() - 1)];

        let elements = match self.rng.random_range(0..4) {
            0 => {
                vec![
                    ElementInfo::new(
                        Pattern::Repetition(
                            Box::new(named_pattern(first)),
                            RepetitionQuantifier::OneOrMore,
                        ),
                        vec![first],
                        true,
                        true,
                    ),
                    ElementInfo::new(
                        Pattern::Permute(vec![named_symbol(second), named_symbol(third)]),
                        vec![second, third],
                        true,
                        true,
                    ),
                ]
            }
            1 => {
                vec![
                    ElementInfo::new(
                        Pattern::Repetition(
                            Box::new(Pattern::Group(Box::new(Pattern::Alternation(
                                vec![
                                    named_pattern(first),
                                    Pattern::Concat(vec![
                                        named_pattern(first),
                                        named_pattern(second),
                                    ]),
                                ],
                            )))),
                            RepetitionQuantifier::Range(1, 2),
                        ),
                        vec![first, second],
                        true,
                        false,
                    ),
                    ElementInfo::new(
                        Pattern::Repetition(
                            Box::new(named_pattern(third)),
                            RepetitionQuantifier::OneOrMore,
                        ),
                        vec![third],
                        true,
                        true,
                    ),
                ]
            }
            2 if allow_empty_match => {
                vec![
                    ElementInfo::new(
                        Pattern::Repetition(
                            Box::new(Pattern::Group(Box::new(Pattern::Alternation(
                                vec![named_pattern(first), named_pattern(second)],
                            )))),
                            RepetitionQuantifier::ZeroOrMore,
                        ),
                        vec![first, second],
                        false,
                        false,
                    ),
                    ElementInfo::new(
                        Pattern::Repetition(
                            Box::new(named_pattern(third)),
                            RepetitionQuantifier::AtMostOne,
                        ),
                        vec![third],
                        false,
                        true,
                    ),
                ]
            }
            _ => {
                vec![
                    ElementInfo::new(
                        Pattern::Permute(vec![named_symbol(first), named_symbol(second)]),
                        vec![first, second],
                        true,
                        true,
                    ),
                    ElementInfo::new(
                        Pattern::Repetition(
                            Box::new(Pattern::Group(Box::new(Pattern::Alternation(
                                vec![
                                    named_pattern(third),
                                    Pattern::Concat(vec![
                                        named_pattern(third),
                                        named_pattern(first),
                                    ]),
                                ],
                            )))),
                            RepetitionQuantifier::OneOrMore,
                        ),
                        vec![third, first],
                        true,
                        false,
                    ),
                ]
            }
        };

        self.finalize_pattern(elements)
    }

    fn finalize_pattern(&self, elements: Vec<ElementInfo>) -> (String, PatternMetadata) {
        let safe_skip_symbols = self.safe_skip_symbols(&elements);
        let pattern = Pattern::Concat(
            elements
                .into_iter()
                .map(|element| element.pattern)
                .collect(),
        );
        let metadata = PatternMetadata::from_pattern(&pattern, safe_skip_symbols);

        (pattern.to_string(), metadata)
    }

    /// Generate an AFTER MATCH SKIP clause using current pattern metadata.
    pub fn generate_after_match_skip(&mut self) -> String {
        let safe_symbols = self
            .pattern_metadata
            .as_ref()
            .map(|metadata| metadata.get_safe_skip_symbols().to_vec())
            .unwrap_or_default();

        if matches!(
            self.profile,
            FuzzProfile::SkipHeavy | FuzzProfile::PathHistoryHeavy
        ) {
            return match self.rng.random_range(0..8) {
                0 => "AFTER MATCH SKIP PAST LAST ROW".to_string(),
                1..=3 => "AFTER MATCH SKIP TO NEXT ROW".to_string(),
                4 | 5 if !safe_symbols.is_empty() => {
                    let symbol =
                        safe_symbols[self.rng.random_range(0..safe_symbols.len())];
                    format!("AFTER MATCH SKIP TO FIRST {symbol}")
                }
                6 | 7 if !safe_symbols.is_empty() => {
                    let symbol =
                        safe_symbols[self.rng.random_range(0..safe_symbols.len())];
                    format!("AFTER MATCH SKIP TO LAST {symbol}")
                }
                _ => "AFTER MATCH SKIP TO NEXT ROW".to_string(),
            };
        }

        match self.rng.random_range(0..6) {
            0 | 1 => "AFTER MATCH SKIP PAST LAST ROW".to_string(),
            2 | 3 => "AFTER MATCH SKIP TO NEXT ROW".to_string(),
            4 if !safe_symbols.is_empty() => {
                let symbol = safe_symbols[self.rng.random_range(0..safe_symbols.len())];
                format!("AFTER MATCH SKIP TO FIRST {symbol}")
            }
            5 if !safe_symbols.is_empty() => {
                let symbol = safe_symbols[self.rng.random_range(0..safe_symbols.len())];
                format!("AFTER MATCH SKIP TO LAST {symbol}")
            }
            _ => "AFTER MATCH SKIP PAST LAST ROW".to_string(),
        }
    }

    /// Generate predicates from an explicit semantic support policy.
    pub fn generate_defines(&mut self) -> String {
        let symbols = self.current_symbols();
        if self.precedence_mode {
            return symbols
                .iter()
                .map(|symbol| format!("{symbol} AS {}", symbol.to_ascii_lowercase()))
                .collect::<Vec<_>>()
                .join(",\n    ");
        }
        if self.define_generation == DefineGeneration::MatchAware {
            return self.generate_match_aware_defines();
        }
        symbols
            .iter()
            .map(|symbol| format!("{symbol} AS {}", self.simple_define_atom(*symbol)))
            .collect::<Vec<_>>()
            .join(",\n    ")
    }

    pub(super) fn generate_precedence_pattern(&mut self) -> (Pattern, PatternMetadata) {
        // Keep the original six regressions, but make most cases recursive.
        let mut pattern = match self.rng.random_range(0..36) {
            0 => Pattern::Alternation(vec![
                named_pattern('A'),
                Pattern::Concat(vec![named_pattern('A'), named_pattern('B')]),
            ]),
            1 => Pattern::Alternation(vec![
                Pattern::Concat(vec![named_pattern('A'), named_pattern('B')]),
                Pattern::Concat(vec![named_pattern('A'), named_pattern('C')]),
            ]),
            2 => Pattern::Concat(vec![
                Pattern::Group(Box::new(Pattern::Alternation(vec![
                    named_pattern('A'),
                    named_pattern('B'),
                ]))),
                named_pattern('C'),
            ]),
            3 => Pattern::Alternation(vec![
                Pattern::Repetition(
                    Box::new(named_pattern('A')),
                    RepetitionQuantifier::OneOrMore,
                ),
                Pattern::Concat(vec![named_pattern('A'), named_pattern('B')]),
            ]),
            4 => Pattern::Alternation(vec![
                Pattern::Group(Box::new(Pattern::Concat(vec![
                    named_pattern('A'),
                    named_pattern('B'),
                ]))),
                named_pattern('A'),
            ]),
            5 => Pattern::Alternation(vec![
                named_pattern('A'),
                named_pattern('B'),
                named_pattern('C'),
            ]),
            _ => self.precedence_node(3, 6),
        };
        // These queries show empty matches. Keep nullable branches in Trino
        // comparisons, but make the whole pattern consume a row so its result
        // cannot depend on a partition-end start.
        if self.trino_compatible && pattern.structural_info().can_match_empty() {
            pattern = Pattern::Concat(vec![
                Pattern::Group(Box::new(pattern)),
                named_pattern('A'),
            ]);
        }
        let mut parts = Vec::new();
        if self.rng.random_bool(0.1) {
            parts.push(Pattern::Symbol(Symbol::Start));
        }
        let end_anchor = self.rng.random_bool(0.1);
        if matches!(pattern, Pattern::Alternation(_)) && (!parts.is_empty() || end_anchor)
        {
            pattern = Pattern::Group(Box::new(pattern));
        }
        parts.push(pattern);
        if end_anchor {
            parts.push(Pattern::Symbol(Symbol::End));
        }
        pattern = Pattern::Concat(parts);
        let metadata = PatternMetadata::from_pattern(&pattern, Vec::new());
        (pattern, metadata)
    }

    fn precedence_node(&mut self, depth: usize, leaves: usize) -> Pattern {
        let base = if depth == 0 || leaves == 1 {
            named_pattern(PATTERN_SYMBOLS[self.rng.random_range(0..3)])
        } else {
            let left = self.rng.random_range(1..leaves);
            let parts = vec![
                self.precedence_node(depth - 1, left),
                self.precedence_node(depth - 1, leaves - left),
            ];
            Pattern::Group(Box::new(if self.rng.random_bool(0.5) {
                Pattern::Alternation(parts)
            } else {
                Pattern::Concat(parts)
            }))
        };
        if self.rng.random_bool(0.6) {
            Pattern::Repetition(Box::new(base), self.generate_quantifier())
        } else {
            base
        }
    }

    pub(super) fn generate_pattern_element(
        &mut self,
        symbols: &[char],
        allow_exclusions: bool,
    ) -> ElementInfo {
        let roll = self.rng.random_range(0..100);
        match self.profile {
            FuzzProfile::ExclusionHeavy if allow_exclusions => {
                if roll < 42 {
                    self.exclusion_element(symbols)
                } else if roll < 62 {
                    self.simple_symbol_element(symbols)
                } else if roll < 78 {
                    self.alternation_element(symbols)
                } else if roll < 90 {
                    self.group_element(symbols)
                } else {
                    self.permute_element(symbols)
                }
            }
            FuzzProfile::OptimizerHeavy => {
                if roll < 28 {
                    self.alternation_element(symbols)
                } else if roll < 50 {
                    self.group_element(symbols)
                } else if roll < 72 {
                    self.permute_element(symbols)
                } else if roll < 90 {
                    self.simple_symbol_element(symbols)
                } else if allow_exclusions {
                    self.exclusion_element(symbols)
                } else {
                    self.simple_symbol_element(symbols)
                }
            }
            _ => {
                if roll < 42 {
                    self.simple_symbol_element(symbols)
                } else if roll < 60 {
                    self.alternation_element(symbols)
                } else if roll < 78 {
                    self.permute_element(symbols)
                } else if roll < 90 {
                    self.group_element(symbols)
                } else if allow_exclusions {
                    self.exclusion_element(symbols)
                } else {
                    self.simple_symbol_element(symbols)
                }
            }
        }
    }

    pub(super) fn simple_symbol_element(&mut self, symbols: &[char]) -> ElementInfo {
        let symbol = self.pick_symbol(symbols);
        let (pattern, mandatory) =
            self.with_optional_quantifier(named_pattern(symbol), false);
        ElementInfo::new(pattern, vec![symbol], mandatory, true)
    }

    pub(super) fn exclusion_element(&mut self, symbols: &[char]) -> ElementInfo {
        let symbol = self.pick_symbol(symbols);
        let base = Pattern::Group(Box::new(Pattern::Exclude(named_symbol(symbol))));
        let (pattern, mandatory) = self.with_optional_quantifier(base, true);
        ElementInfo::new(pattern, vec![symbol], mandatory, false)
    }

    pub(super) fn permute_element(&mut self, symbols: &[char]) -> ElementInfo {
        let selected = self.pick_unique_symbols(symbols, 2, 3);
        let base = Pattern::Permute(
            selected
                .iter()
                .copied()
                .map(named_symbol)
                .collect::<Vec<_>>(),
        );
        ElementInfo::new(base, selected, true, true)
    }

    pub(super) fn group_element(&mut self, symbols: &[char]) -> ElementInfo {
        let selected = self.pick_unique_symbols(symbols, 2, 2);
        let base = Pattern::Group(Box::new(Pattern::Concat(
            selected
                .iter()
                .copied()
                .map(|symbol| {
                    let base = named_pattern(symbol);
                    if self.rng.random_bool(0.35) {
                        self.with_optional_quantifier(base, false).0
                    } else {
                        base
                    }
                })
                .collect::<Vec<_>>(),
        )));
        let (pattern, mandatory) = self.with_optional_quantifier(base, true);
        ElementInfo::new(pattern, selected, mandatory, false)
    }

    pub(super) fn alternation_element(&mut self, symbols: &[char]) -> ElementInfo {
        let prefix = self.pick_symbol(symbols);
        let second = self.pick_different_symbol(symbols, prefix);
        let third = self.pick_different_symbol(symbols, second);
        let branch_count = if self.rng.random_bool(0.2) { 3 } else { 2 };
        let mut branches = vec![
            named_pattern(prefix),
            Pattern::Concat(vec![named_pattern(prefix), named_pattern(second)]),
        ];
        if branch_count == 3 {
            branches.push(named_pattern(third));
        }
        for branch in &mut branches {
            if self.rng.random_bool(0.35) {
                *branch = self.with_optional_quantifier(branch.clone(), false).0;
            }
        }

        let base = Pattern::Group(Box::new(Pattern::Alternation(branches)));
        let (pattern, mandatory) = self.with_optional_quantifier(base, true);
        let mut element_symbols = vec![prefix, second];
        if branch_count == 3 {
            element_symbols.push(third);
        }
        element_symbols.sort_unstable();
        element_symbols.dedup();

        ElementInfo::new(pattern, element_symbols, mandatory, false)
    }

    fn with_optional_quantifier(
        &mut self,
        base: Pattern,
        bounded: bool,
    ) -> (Pattern, bool) {
        let repetition_heavy = matches!(
            self.profile,
            FuzzProfile::OptimizerHeavy | FuzzProfile::EmptyHeavy
        );
        let keep_unquantified_probability = match (bounded, repetition_heavy) {
            (false, true) => 0.25,
            (false, false) => 0.48,
            (true, true) => 0.35,
            (true, false) => 0.62,
        };
        let pattern = if self.rng.random_bool(keep_unquantified_probability) {
            base
        } else {
            let quantifier = if bounded {
                match self.rng.random_range(0..4) {
                    0 => RepetitionQuantifier::AtMostOne,
                    1 => RepetitionQuantifier::Exactly(2),
                    2 => RepetitionQuantifier::AtMost(2),
                    _ => RepetitionQuantifier::Range(1, 2),
                }
            } else {
                self.generate_quantifier()
            };
            let inner = match base {
                Pattern::Symbol(_) | Pattern::Group(_) => base,
                other => Pattern::Group(Box::new(other)),
            };
            Pattern::Repetition(Box::new(inner), quantifier)
        };
        let mandatory = !pattern.structural_info().can_match_empty();
        (pattern, mandatory)
    }

    pub(super) fn generate_quantifier(&mut self) -> RepetitionQuantifier {
        match self.rng.random_range(0..7) {
            0 => RepetitionQuantifier::ZeroOrMore,
            1 => RepetitionQuantifier::OneOrMore,
            2 => RepetitionQuantifier::AtMostOne,
            3 => RepetitionQuantifier::Exactly(2),
            4 => RepetitionQuantifier::AtLeast(1),
            5 => RepetitionQuantifier::AtMost(2),
            _ => RepetitionQuantifier::Range(1, 2),
        }
    }

    pub(super) fn ensure_pattern_has_two_symbols(
        &mut self,
        symbols: &[char],
        elements: &mut Vec<ElementInfo>,
    ) {
        let used = sorted_unique_symbols(elements);
        if used.len() >= 2 {
            return;
        }

        let symbol = symbols
            .iter()
            .copied()
            .find(|candidate| !used.contains(candidate))
            .unwrap_or(symbols[0]);
        elements.push(ElementInfo::new(
            named_pattern(symbol),
            vec![symbol],
            true,
            true,
        ));
    }

    pub(super) fn ensure_pattern_has_mandatory_row(
        &mut self,
        symbols: &[char],
        elements: &mut Vec<ElementInfo>,
    ) {
        if elements.iter().any(|element| element.mandatory) {
            return;
        }

        elements.push(ElementInfo::new(
            named_pattern(symbols[0]),
            vec![symbols[0]],
            true,
            true,
        ));
    }

    pub(super) fn make_pattern_empty_match_capable(
        &mut self,
        symbols: &[char],
        elements: &mut Vec<ElementInfo>,
    ) {
        elements
            .retain(|element| matches!(element.pattern, Pattern::Symbol(Symbol::Start)));

        let first = symbols[0];
        let second = symbols[1];
        elements.push(ElementInfo::new(
            Pattern::Repetition(
                Box::new(named_pattern(first)),
                RepetitionQuantifier::ZeroOrMore,
            ),
            vec![first],
            false,
            true,
        ));
        elements.push(ElementInfo::new(
            Pattern::Repetition(
                Box::new(named_pattern(second)),
                RepetitionQuantifier::AtMostOne,
            ),
            vec![second],
            false,
            true,
        ));
    }

    pub(super) fn safe_skip_symbols(&self, elements: &[ElementInfo]) -> Vec<char> {
        let mut safe = Vec::new();
        let mut seen_mandatory = false;
        let mut before_first_mandatory = BTreeSet::new();

        for element in elements {
            if !seen_mandatory {
                before_first_mandatory.extend(element.symbols.iter().copied());
            } else if element.mandatory && element.safe_skip_candidate {
                for symbol in &element.symbols {
                    if !before_first_mandatory.contains(symbol) && !safe.contains(symbol)
                    {
                        safe.push(*symbol);
                    }
                }
            }

            if element.mandatory {
                seen_mandatory = true;
            }
        }

        safe
    }
}
