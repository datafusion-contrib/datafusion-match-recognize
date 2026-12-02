# Pattern compilation and precedence

`PATTERN` describes which row sequences may match and how to choose among
successful matches. Planning compiles those choices into an ordered
nondeterministic finite automaton (NFA).

This chapter follows a pattern from its shared syntax tree through
simplification and graph construction. SQL spelling and supported syntax are
listed in the [SQL reference](../sql/reference.md). The
[matching runtime](../runtime/matching.md) explains how threads advance
through the compiled graph.

<a id="ordered-nfa"></a>

## Why the automaton is ordered

Consider:

```sql
PATTERN (A+ (B | C) D)
```

`A`, `B`, `C`, and `D` name `DEFINE` conditions. A row can satisfy more than
one condition, and a condition can depend on the history already accumulated
by one NFA thread. After one `A`, the matcher must retain both the choice
to repeat `A` and the choice to leave the repetition. At `B | C`, both branches
can remain viable until a predicate or a later row distinguishes them.

The NFA represents these possibilities as paths through an immutable graph.
A candidate scan can advance several threads from one start position. Each
thread records its graph position and selected rows. Stateful threads can
also carry aggregate or navigation state. Execution may discard a thread
when a preferred thread has the same future matching possibilities. Choosing
one branch at `B | C` before considering later rows could lose the only path
that reaches `D`.

Possibility and preference are separate:

- an earlier alternative has priority over a later alternative;
- continuing a greedy repetition has priority over leaving it;
- leaving a reluctant repetition has priority over continuing it; and
- an enclosing repetition decision is compared before a choice nested inside
  that repetition.

Precedence cannot make a predicate true. If only `C` can consume the current
row, the `C` branch survives even though `B` appears first. Greedy repetition
is not irrevocable either: the lower-priority exit path remains available if
the preferred longer path later fails.

<a id="pattern-normalization"></a>

## Simplification preserves selection

Compilation begins with a shared `Pattern` tree, the complete declared symbol
domain, and any facts that planning can prove. Normalization removes identities,
folds impossible structures, simplifies anchors and nested quantifiers, and may
introduce an internal possessive repetition. Every rewrite must preserve which
match wins at each search start, including its rows and symbol assignments.

The normalized result has one of three forms:

| Result | Meaning | Graph outcome |
| --- | --- | --- |
| `Ast(pattern)` | A row-pattern tree remains. | Lower the tree and connect it to one accepting sink. |
| `Epsilon` | The pattern accepts without consuming a row. | Add an epsilon route to the accepting sink. |
| `Never` | No input can match. | Use a canonical non-accepting one-state graph. |

Structural normalization always runs. Data-derived pruning requires facts for
the complete scope represented by the pattern:

| Evidence | Meaning |
| --- | --- |
| `SymbolStatus::False` | The symbol matches no row in the evidence scope. |
| `SymbolStatus::True` | The symbol matches every row in that scope. |
| `SymbolStatus::Unknown` | No constant result is known. |
| Disjoint symbols | The two symbols cannot match the same row. |
| Symbol implication | Matching the left symbol implies matching the right. |

An implication is not sufficient if replacing one labeled history with another
can change a later decision. Equal row predicates do not justify removing a
branch when a later condition can distinguish labels, for example through
`COUNT(A.x) = 0`. Physical planning therefore supplies implication facts only
when every `DEFINE` route is `Static`. Evidence names are normalized to ASCII
lowercase.

Static physical planning also shares identical, fixed symbol prefixes of
adjacent alternatives. For example, `(A B) | A` consumes A once before choosing
between B and an empty suffix, preserving the greedy preference of `A B?`.
Reversing the alternatives preserves the shorter-first preference instead.
Mandatory copies of identical fixed symbol words can also be shared:
`A{5} B | A{2} B` becomes `A{2} (A{3} B | B)`, and the same applies to
multi-symbol words such as `(A B){2}`. A positive lower bound also supplies a
fixed prefix: `A+ B | A+ C` becomes `A (A* B | A* C)`. Sharing mandatory copies
subtracts their count from the lower bound and any finite upper bound. Each
remaining repetition keeps its preference inside its original alternative.
An identical variable repetition and its following fixed word can also form a
shared prefix. For example, `X* B C | X* B` becomes `X* B (C | ε)` when the
DEFINEs prove that X and B cannot match the same row. The first B then determines
the sole possible split. The same proof applies to a repeated fixed word such
as `(X Y)*`, because every additional copy must start with X. With an
overlapping delimiter, each branch retains its own choice of repetition length.
Variable-length or branching repetition bodies, possessive markers, anchors
and exclusions stay outside the shared prefix.
Stateful programs retain their original branches: sharing a prefix could
change evaluations of volatile aggregate arguments.

![With Static DEFINEs COLD below 20 and FREEZING below 19, COLD followed by FREEZING in an alternation simplifies to COLD. Reversing the alternatives keeps both branches: temperature 18 is labeled FREEZING, while 19 is labeled COLD.](../diagrams/ordered-pruning.svg)

In this Static example, every FREEZING row also satisfies COLD. The arrows
show simplification and the resulting classifiers: only the later FREEZING
branch can disappear without changing the selected label.

In the physical plan, pruning removes the `FREEZING` alternative from `pattern`
(simplifying `COLD|FREEZING` to `COLD`), while its declared symbol and prepared
Boolean column remain so the symbol domain stays stable. Reversing the
alternatives (`FREEZING|COLD`) keeps both branches in the physical plan.

Disjointness can prove that a repetition cannot consume a row needed by its
continuation. In that case the optimizer may promote an unbounded repetition to an
internal possessive form. The graph then suppresses the exit path only while
the repetition can consume the current row in another iteration.

For `COLD+ WARM`, the predicates `temperature < 20` and `temperature >= 20`
are disjoint. The resulting plan packs the disjoint temperature comparisons and
displays `COLD++ WARM`: the additional `+` marks the internal possessive form.
See [Lane admission](../runtime/matching.md#lane-scan) for how specialized
scanners use this compiled form.

<a id="pattern-lowering"></a>

## Pattern nodes become graph fragments

The compiler builds a private Thompson-style draft. Each pattern node produces
an entry and exit that can be connected to surrounding fragments.

| Pattern node | Draft fragment |
| --- | --- |
| Named symbol | One row-consuming transition. |
| `^` or `$` | A conditional epsilon transition for partition start or end. |
| Exclusion | A named-symbol fragment whose source state is marked excluded. SQL adaptation admits named symbols only. |
| Concatenation | Child fragments joined in order; an empty list is one epsilon fragment. |
| Group | The inner fragment unchanged. |
| Alternation | Ordered branches between a shared entry and exit; an empty list is invalid. |
| Repetition | Required copies, optional copies, bypasses, or an unbounded loop derived from its bounds. |
| `PERMUTE` | A declaration-order-preserving shared-prefix tree of the distinct complete orderings; an empty list is invalid. |

An epsilon transition changes graph state without consuming a row. The epsilon
closure of a state exposes every position reachable in that way. After the
first `A` in the example, closure exposes both another `A` transition and the
exit toward `B | C`.

Each draft state has at most one named transition. Epsilon fanout retains its
construction order, which allows final validation to derive stable precedence
data.

Compilation derives distinct closure views for a physical partition start, an
interior row, the virtual partition end, and the combined start/end position
of an empty partition. A nullable pattern such as `A*` can therefore accept at
an anchor without a fabricated row or symbol.

`PERMUTE` does not require a separate runtime construct. Lowering shares common
prefixes among ordinary concatenation and alternation fragments, and repeated
symbols deduplicate identical complete orderings.

<a id="quantifiers-and-precedence"></a>

## Quantifiers and match precedence

SQL supplies the same bounds with greedy or reluctant preference:

| Greedy SQL | Reluctant SQL | Shared greedy form | Bounds |
| --- | --- | --- | --- |
| `*` | `*?` | `ZeroOrMore` | zero to unbounded |
| `+` | `+?` | `OneOrMore` | one to unbounded |
| `?` | `??` | `AtMostOne` | zero to one |
| `{n}` | `{n}?` | `Exactly(n)` | `n` to `n` |
| `{n,}` | `{n,}?` | `AtLeast(n)` | `n` to unbounded |
| `{,m}` | `{,m}?` | `AtMost(m)` | zero to `m` |
| `{n,m}` | `{n,m}?` | `Range(n, m)` | `n` to `m`; `n > m` is invalid |

The shared reluctant variants append `Reluctant` to the corresponding name,
for example `OneOrMoreReluctant` or `RangeReluctant(n, m)`. Bounds determine
which sequences are possible; preference orders the successful paths.

The SQL frontend rejects possessive `A++` and directly stacked bounds such
as `A{2}{2}`. Parentheses make nested repetition explicit, for example
`(A+)?` or `(A+?)+`.

The Rust API can construct nested `Pattern::Repetition` values directly.
The shared optimizer normalizes their greedy bounds:

| Outer greedy bound | Inner greedy bound | Normalized form |
| --- | --- | --- |
| `AtMostOne` | `OneOrMore` over `A` | `A*` |
| `OneOrMore` | `OneOrMore` over `A` | `A+` |

Before graph construction, a structural pass also combines runs of the same
named symbol. It removes neutral groups and zero/one repetitions, adds adjacent
count bounds with compatible preference, and multiplies nested bounds when
their first distinct successful lengths retain the same order. It applies
recursively, including when optional predicate-based pruning is disabled.
The same pass runs after semantic simplification to combine runs exposed by
duplicate-branch removal or complete-scope pruning.

For example, `(A?){4000} A{4000}` becomes `A{4000,8000}` before the compiler
allocates its graph or computes epsilon closures. Both versions classify every
consumed row as A and prefer the longest successful match. Matching reluctant
runs retain shortest-match preference instead; fixed counts have no preference
choice.

Nested fixed outer counts can combine inner count intervals. Variable outer
counts combine only when the inner minimum is zero or one and both variable
levels have the same preference. Gapped counts, conflicting preferences,
possessive choices, different names and different exclusion flags remain
separate. Checked bound arithmetic retains the original structure on overflow.
This pass does not collapse repetitions of a multi-symbol subpattern.

Equal accepted lengths alone are insufficient. `(A{2,3}){1,2}` can prefer three
rows when four are available, whereas `A{2,6}` prefers four; it stays nested.
Likewise, `(A{2}){0,2}` admits only lengths zero, two and four, so it cannot
become `A{0,4}`. The
[independent reference tests](../../match-recognize/src/nfa/pattern_optimizer/tests_symbol_runs.rs)
check selected histories and suffix competition as well as accepted lengths.

The shared pattern model also contains optimizer-produced possessive variants.
Their display spelling adds `+`, so optimized output may show `A++` even though
the SQL frontend rejects that spelling as input. Bound-source planning,
programmatic logical-node construction, and executable Substrait import also
reject caller-supplied possessive variants, including fixed-count forms. These
markers describe proven internal row-local exit suppression. They do not
provide general atomic repetition for arbitrary composite, nullable, or anchored
pattern bodies. Internal optimization and logical-plan rebuilding retain them;
source export preserves the original greedy or reluctant request.

The optimizer introduces these markers only for unbounded loops (`*`, `+`, and
`{n,}`). Finite repeats retain their ordinary greedy or reluctant preference;
the compiler emits no exit-suppression controls for their optional copies. A
bounded tail can therefore keep compressed Lane execution after a promoted
unbounded prefix.

Alternation edges follow source order. Greedy repetitions place continuation
before exit; reluctant repetitions place exit before continuation. This applies
to each viable copy of a bounded optional tail as well as unbounded loops.
Required copies keep their ordinary order. An exact count has no repetition
choice, so `{n}` and `{n}?` have the same behavior.

The preference belongs to each repetition, including nested repetitions.
Normalization cannot discard it merely because two trees accept the same row
sequences. A reluctant repeat also cannot be promoted to a greedy possessive
form using the disjointness rewrite described above.

Compact-path analysis excludes variable reluctant repetitions because its
endpoint comparison prefers longer matches. Exact counts retain their usual
eligibility. The [matching reference](../runtime/matching.md#compact-paths)
distinguishes this guard from Lane and Halo admission.

Each parent state's ordered closure ranks consuming outcomes and acceptance
together. A path records the rank chosen when consuming a row; complete
candidates also record acceptance's rank. The first differing decision wins,
so accepting a shorter match can outrank a lower-priority continuation.
Anchored ranks use the partition position and whether its end is known.
Possessive suppression remains a separate graph control.

<a id="compiled-automaton"></a>

## Validation freezes the shared automaton

The draft is mutable only inside compilation. Final validation checks every target,
resolves names against the complete declared symbol list, and derives closure,
anchor, reachability, precedence, row-bound, possessive-control, and structural
specialization data. The resulting `CompiledAutomaton` is immutable and can be
shared by every physical partition and runtime thread.

The compiler also records up to eight necessary symbol clauses with offsets
from the start of a match. For `A{1,4} (B | C)`, every match consumes either
`B` or `C` between offsets 1 and 4. Neither symbol alone is required.
Repeated occurrences can give separate bounds, as with the two `B` rows in
`A B{2}`. The existing required-symbol mask covers singleton requirements
independently of the eight-clause limit.

`CompiledAutomaton::compile_with_limits` is the production crate entry point and
accepts explicit limits. `CompiledAutomaton::compile` (gated behind
`#[cfg(any(test, feature = "internal-bench"))]`) uses the default limits. Both
receive the complete declared symbol list, including symbols removed from the
active graph.

The declared domain remains stable even when optimization removes a symbol
from the active graph:

- slot 0 is the reserved `Empty` program placeholder;
- user symbols receive dense `SymbolId` values from 1 in declaration order;
- epsilon edges are stored separately from symbol transitions;
- undeclared transition names and more than 65,535 declared user symbols are
  rejected; and
- exact spelling is resolved first, followed by ASCII-lowercase lookup. If
  declarations differ only by case, an inexact lookup selects the first
  declared slot with that lowercase spelling.

When the domain contains more than 64 slots, including slot 0, the compiler
does not retain a reachable-symbol bitmap. Runtime equivalence checks continue
without that shortcut. Compact-path metadata and the source-payload byte floor
describe graph shape and a stable storage lower bound only; runtime still
checks predicates, output, skip policy, state, and configuration before
selecting a specialized matching route.

The graph contains no mutable thread state, output policy, retained input,
or restart behavior. Those belong to [match state](../runtime/match_state.md),
[streaming](../runtime/streaming.md), [matching](../runtime/matching.md), and
[output](../runtime/output.md).

<a id="pattern-compile-limits"></a>

## Limits and compilation failures

| Limit | Charged work |
| --- | --- |
| `max_permute_branches` | Distinct complete orderings for one `PERMUTE`. |
| `max_nfa_states` | States estimated and allocated for the completed graph. |
| `max_epsilon_closure_entries` | Closure traversal and retained closure data. |
| `max_dense_transition_cells` | Compiled states × resolved symbol slots, including slot 0. |

The state estimate for `PERMUTE` counts the graph produced by shared-prefix
lowering. Counting complete orderings for the branch limit is independent of
how many states those orderings share.

Defaults and session settings are defined in
[`config.rs`](../../match-recognize/src/config.rs). A limit error
identifies the metric, measured cost or proven minimum, limit, and pattern.
Exhausting a fixed numeric representation is resource exhaustion. An invalid
draft target is an internal error because only the compiler creates draft targets.

Planning and runtime pruning use the same synchronous compiler under
`PatternCompileLimits` and never publish a partial draft or partially validated
table. During runtime pruning, [`pattern_optimization.rs`](../../match-recognize/src/execution/matching/pattern_optimization.rs)
reports completed compilation steps to the stream work governor between
coarse stages so cancellation and yielding checks run without per-edge async
plumbing.

<a id="pattern-code"></a>

## Code and tests

| Concern | Source | Focused evidence |
| --- | --- | --- |
| Compilation API | [`match-recognize/src/nfa/mod.rs`](../../match-recognize/src/nfa/mod.rs) | module overview |
| Normalization and evidence | [`pattern_optimizer/`](../../match-recognize/src/nfa/pattern_optimizer) | [`tests_simplifications.rs`](../../match-recognize/src/nfa/pattern_optimizer/tests_simplifications.rs) and relationship/possessive tests in [`tests.rs`](../../match-recognize/src/nfa/pattern_optimizer/tests.rs) |
| Draft construction and validation | [`compiler.rs`](../../match-recognize/src/nfa/compiler.rs) and [`compilation/`](../../match-recognize/src/nfa/compilation) | [`normalized_compile_tests.rs`](../../match-recognize/src/nfa/compilation/compiled/normalized_compile_tests.rs) and [`finalization_tests.rs`](../../match-recognize/src/nfa/compilation/compiled/finalization_tests.rs) |
| Immutable graph and accessors | [`types/mod.rs`](../../match-recognize/src/nfa/types/mod.rs) | graph-domain and accessor tests in [`finalization_tests.rs`](../../match-recognize/src/nfa/compilation/compiled/finalization_tests.rs) and [`normalized_compile_tests.rs`](../../match-recognize/src/nfa/compilation/compiled/normalized_compile_tests.rs) |

Run `cargo test -p datafusion-match-recognize --lib nfa::` from the workspace root for
the focused NFA suite. The [troubleshooting guide](../troubleshooting.md) starts
from observed planning or runtime symptoms.
