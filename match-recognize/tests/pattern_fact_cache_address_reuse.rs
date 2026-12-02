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

//! Recycle boxed pattern storage to expose stale facts through the public optimizer.

use datafusion_match_recognize::planning::{
    NormalizedPattern, Pattern, RepetitionQuantifier, Symbol,
};
use datafusion_match_recognize::test_support::PatternOptimizer;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

const CACHED_BLOCKS: usize = 16;

thread_local! {
    // Const TLS does not allocate; other tests/threads cannot pollute a measurement.
    static REQUESTED_BYTES: Cell<Option<usize>> = const { Cell::new(None) };
}

struct PatternAllocator {
    busy: AtomicBool,
    len: AtomicUsize,
    blocks: [AtomicPtr<u8>; CACHED_BLOCKS],
}

#[global_allocator]
static ALLOCATOR: PatternAllocator = PatternAllocator {
    busy: AtomicBool::new(false),
    len: AtomicUsize::new(0),
    blocks: [const { AtomicPtr::new(null_mut()) }; CACHED_BLOCKS],
};

impl PatternAllocator {
    fn lock(&self) {
        while self
            .busy
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }

    fn take(&self) -> *mut u8 {
        self.lock();
        let len = self.len.load(Ordering::Relaxed);
        let block = if len == 0 {
            null_mut()
        } else {
            self.len.store(len - 1, Ordering::Relaxed);
            self.blocks[len - 1].swap(null_mut(), Ordering::Relaxed)
        };
        self.busy.store(false, Ordering::Release);
        block
    }

    fn keep(&self, block: *mut u8) -> bool {
        self.lock();
        let len = self.len.load(Ordering::Relaxed);
        let kept = len < CACHED_BLOCKS;
        if kept {
            self.blocks[len].store(block, Ordering::Relaxed);
            self.len.store(len + 1, Ordering::Relaxed);
        }
        self.busy.store(false, Ordering::Release);
        kept
    }
}

// SAFETY: Only exact Pattern layouts enter this fixed pool. Each cached System
// block has one owner, transferred under the lock. Other layouts and excess
// frees go directly to System. No callback allocates or panics under the lock.
unsafe impl GlobalAlloc for PatternAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = REQUESTED_BYTES.try_with(|total| {
            if let Some(bytes) = total.get() {
                total.set(Some(bytes.saturating_add(layout.size())));
            }
        });
        if layout == Layout::new::<Pattern>() {
            let block = self.take();
            if !block.is_null() {
                return block;
            }
        }
        // SAFETY: Pass the caller's unchanged allocation layout to System.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if layout == Layout::new::<Pattern>() && self.keep(block) {
            return;
        }
        // SAFETY: This uncached block came from System with this same layout.
        unsafe { System.dealloc(block, layout) }
    }
}

fn symbol(name: &str) -> Pattern {
    Pattern::Symbol(Symbol::Named(name.into()))
}

fn repetition(name: &str, quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Repetition(Box::new(symbol(name)), quantifier)
}

fn prefix(quantifier: RepetitionQuantifier) -> Pattern {
    Pattern::Concat(vec![repetition("X", quantifier), symbol("Q")])
}

#[test]
fn duplicate_branches_preserve_overlapping_repetition() {
    use RepetitionQuantifier::{AtLeast, OneOrMore, OneOrMorePossessive, ZeroOrMore};

    let status = HashMap::new();
    let disjoint = [("X", "Q"), ("X", "Z"), ("Q", "Z")]
        .map(|(left, right)| (left.to_string(), right.to_string()));
    let optimizer = PatternOptimizer::new(&status).with_disjoint_symbols(&disjoint);
    let cases = [
        ("duplicate branches", OneOrMore, OneOrMore),
        ("normalize-equal branches", AtLeast(1), OneOrMore),
        ("zero-or-more tail", OneOrMore, ZeroOrMore),
    ];
    // Compute every case before comparing: a baseline failure must expose all
    // three variants rather than stop at the first incorrect optimization.
    let results = cases.map(|(label, second_quantifier, tail_quantifier)| {
        let pattern = Pattern::Concat(vec![
            Pattern::Group(Box::new(Pattern::Alternation(vec![
                prefix(OneOrMore),
                prefix(second_quantifier),
            ]))),
            repetition("Z", tail_quantifier.clone()),
            symbol("Z"),
        ]);
        let expected = NormalizedPattern::Ast(Pattern::Concat(vec![
            repetition("X", OneOrMorePossessive),
            symbol("Q"),
            repetition(
                "Z",
                if tail_quantifier == ZeroOrMore {
                    OneOrMore
                } else {
                    AtLeast(2)
                },
            ),
        ]));
        (label, optimizer.optimize(&pattern), expected)
    });
    assert!(
        results
            .iter()
            .all(|(_, actual, expected)| actual == expected),
        "stale pattern facts after address reuse: {results:#?}"
    );
}

#[test]
fn nullable_concat_reuses_repeated_symbol_follow_storage() {
    let optimize_bytes = |count| {
        let pattern = Pattern::Concat(
            (0..count)
                .map(|_| repetition("A", RepetitionQuantifier::AtMostOne))
                .collect(),
        );
        let status = HashMap::new();
        let optimizer = PatternOptimizer::new(&status);
        REQUESTED_BYTES.with(|total| total.set(Some(0)));
        let actual = optimizer.optimize(&pattern);
        let bytes = REQUESTED_BYTES.with(|total| total.replace(None).unwrap());
        assert_eq!(
            actual,
            NormalizedPattern::Ast(repetition(
                "A",
                RepetitionQuantifier::Range(0, count)
            )),
        );
        bytes
    };
    let small = optimize_bytes(128);
    let large = optimize_bytes(512);
    println!("nullable concat allocation requests: 128={small}, 512={large}");
    assert!(
        large <= small * 6,
        "four times as many repeated nullable symbols must not allocate quadratic suffix copies: {small} -> {large}"
    );
}
