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

mod support;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use datafusion_match_recognize::internal_bench::CompiledAutomaton;
use datafusion_match_recognize::planning::{
    NormalizedPattern, Pattern, RepetitionQuantifier, Symbol,
};

fn named_symbols(count: usize) -> Vec<Symbol> {
    (0..count)
        .map(|idx| Symbol::Named(((b'A' + idx as u8) as char).to_string()))
        .collect()
}

fn symbol_names(count: usize) -> Vec<String> {
    named_symbols(count)
        .into_iter()
        .map(|symbol| symbol.to_string())
        .collect()
}

fn compile(pattern: Pattern, symbols: Vec<String>) -> CompiledAutomaton {
    CompiledAutomaton::compile(&NormalizedPattern::Ast(pattern), &symbols)
        .expect("benchmark pattern should compile")
}

fn bench_permute_compile(c: &mut Criterion) {
    let mut group = c.benchmark_group("permute_compile");
    group.sample_size(10);

    for count in [3usize, 5, 7] {
        group.bench_function(BenchmarkId::new("unique", count), |b| {
            b.iter(|| {
                compile(Pattern::Permute(named_symbols(count)), symbol_names(count))
            })
        });
    }

    let repeated_symbols = vec![
        Symbol::Named("A".to_string()),
        Symbol::Named("A".to_string()),
        Symbol::Named("B".to_string()),
        Symbol::Named("C".to_string()),
        Symbol::Named("D".to_string()),
        Symbol::Named("E".to_string()),
        Symbol::Named("F".to_string()),
    ];
    let repeated_symbol_names = symbol_names(6);
    group.bench_function("repeated/7_with_pair", |b| {
        b.iter(|| {
            compile(
                Pattern::Permute(repeated_symbols.clone()),
                repeated_symbol_names.clone(),
            )
        })
    });

    group.finish();
}

fn bench_bounded_repetition_compile(c: &mut Criterion) {
    let mut group = c.benchmark_group("bounded_repetition_compile");
    group.sample_size(10);

    for max in [1_000u32, 100_000] {
        group.bench_function(BenchmarkId::new("at_most", max), |b| {
            b.iter(|| {
                compile(
                    Pattern::Repetition(
                        Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
                        RepetitionQuantifier::AtMost(max),
                    ),
                    vec!["A".to_string()],
                )
            })
        });
    }

    group.bench_function("range/2_5", |b| {
        b.iter(|| {
            compile(
                Pattern::Repetition(
                    Box::new(Pattern::Symbol(Symbol::Named("A".to_string()))),
                    RepetitionQuantifier::Range(2, 5),
                ),
                vec!["A".to_string()],
            )
        })
    });

    group.finish();
}

fn bench_repetition_preference_compile(c: &mut Criterion) {
    let mut group = c.benchmark_group("repetition_preference_compile");
    for (name, greedy) in [
        ("optional", RepetitionQuantifier::AtMostOne),
        ("loop", RepetitionQuantifier::OneOrMore),
        ("bounded", RepetitionQuantifier::Range(1, 32)),
    ] {
        for (preference, quantifier) in [
            ("greedy", greedy.clone()),
            ("reluctant", greedy.reluctant_variant().unwrap()),
        ] {
            group.bench_function(BenchmarkId::new(name, preference), |b| {
                b.iter(|| {
                    compile(
                        Pattern::Repetition(
                            Box::new(Pattern::Alternation(vec![
                                Pattern::Symbol(Symbol::Named("A".into())),
                                Pattern::Symbol(Symbol::Named("B".into())),
                            ])),
                            quantifier.clone(),
                        ),
                        symbol_names(2),
                    )
                })
            });
        }
    }
    group.finish();
}

criterion_group! { name = benches; config = support::criterion(); targets = bench_permute_compile,
bench_bounded_repetition_compile,
bench_repetition_preference_compile }
criterion_main!(benches);
