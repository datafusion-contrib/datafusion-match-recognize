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

use std::collections::HashMap;

use crate::core::test_support::{all_matches, generated_pattern, next};
use crate::core::{NormalizedPattern, Pattern, Symbol};
use crate::nfa::{CompiledAutomaton, PatternOptimizer, SymbolStatus};

#[test]
fn optimizer_preserves_reference_under_consistent_symbol_facts() {
    let mut seed = 0x9f26_1006_5d13_2026;
    let mut changes = 0;
    for case in 0..256 {
        let pattern = generated_pattern(&mut seed, 3);
        let length = next(&mut seed, 6) as usize;
        let rows = (0..length)
            .map(|_| {
                ["", "A", "B", "AB", "C", "AC", "BC", "ABC"][next(&mut seed, 8) as usize]
            })
            .collect::<Vec<_>>();
        let names = ["A", "B", "C"];
        let status: HashMap<_, _> = names
            .iter()
            .map(|&name| {
                let truth = if rows.iter().all(|row| !row.contains(name)) {
                    SymbolStatus::False
                } else if rows.iter().all(|row| row.contains(name)) {
                    SymbolStatus::True
                } else {
                    SymbolStatus::Unknown
                };
                (name.to_owned(), truth)
            })
            .collect();
        let mut implies = Vec::new();
        for subset in names {
            for superset in names {
                if subset != superset
                    && rows
                        .iter()
                        .all(|row| !row.contains(subset) || row.contains(superset))
                {
                    implies.push((subset.to_owned(), superset.to_owned()));
                }
            }
        }
        // No disjoint facts means no possessive promotion. Full possessive
        // execution is checked against this raw model in the execution module.
        let optimized = PatternOptimizer::new(&status)
            .with_implies_symbols(&implies)
            .with_allow_pruning(true)
            .optimize(&pattern);
        changes += usize::from(optimized != NormalizedPattern::Ast(pattern.clone()));
        let actual = match optimized {
            NormalizedPattern::Ast(pattern) => all_matches(&pattern, &rows),
            NormalizedPattern::Epsilon => all_matches(&Pattern::Concat(vec![]), &rows),
            NormalizedPattern::Never => vec![],
        };
        assert_eq!(
            actual,
            all_matches(&pattern, &rows),
            "case {case}, pattern={pattern:?}, rows={rows:?}"
        );
    }
    assert!(changes > 0, "the fixed seed must exercise real rewrites");
    println!("optimizer reference: {changes}/256 rewritten cases");
}

#[test]
fn required_anchor_clauses_hold_on_reference_matches() {
    let mut seed = 0x1bd2_724b_3666_abf1;
    let names = ["A", "B", "C"];
    let mut checked = 0;
    for _ in 0..96 {
        let pattern = generated_pattern(&mut seed, 3);
        let graph = CompiledAutomaton::compile(
            &NormalizedPattern::Ast(pattern.clone()),
            &names.map(String::from),
        )
        .unwrap();
        // Every word up to length five. Anchoring both ends forces the
        // reference to recognize the entire word, even if a preferred path
        // could otherwise end earlier. Each row admits exactly one classifier.
        let whole_word = Pattern::Concat(vec![
            Pattern::Symbol(Symbol::Start),
            pattern.clone(),
            Pattern::Symbol(Symbol::End),
        ]);
        for len in 1..=5 {
            for mut code in 0..3_usize.pow(len) {
                let rows: Vec<_> = (0..len)
                    .map(|_| {
                        let name = names[code % 3];
                        code /= 3;
                        name
                    })
                    .collect();
                if all_matches(&whole_word, &rows).is_empty() {
                    continue;
                }
                for anchor in graph.required_anchors() {
                    assert!(
                        rows.iter().enumerate().any(|(offset, row)| {
                            offset >= anchor.min_before
                                && anchor.max_before.is_none_or(|max| offset <= max)
                                && names.iter().enumerate().any(|(bit, name)| {
                                    anchor.mask & (1 << bit) != 0 && row == name
                                })
                        }),
                        "pattern={pattern:?} anchor={anchor:?} rows={rows:?}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100);
}
