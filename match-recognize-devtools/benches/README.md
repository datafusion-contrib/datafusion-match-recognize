# Criterion Benchmark Reference

These benchmarks isolate pattern compilation and physical SQL execution without
the end-to-end test file runner. Run them directly with Cargo:

```bash
cargo bench -p match-recognize-devtools --bench <target> [-- <criterion-args>]
```

## Targets

| Cargo `--bench` target | Source file | Main cost centers |
| --- | --- | --- |
| `nfa_compile_bench` | [`nfa_compile_bench.rs`](nfa_compile_bench.rs) | Expansion-heavy pattern compilation |
| `static_row_loop_bench` | [`static_row_loop_bench.rs`](static_row_loop_bench.rs) | Static physical plans over Arrow batches |
| `stateful_row_loop_bench` | [`stateful_row_loop_bench.rs`](stateful_row_loop_bench.rs) | Deferred history for stateful DEFINEs |

Use `cargo mt bench` for end-to-end TPC-H, TPC-DS, and diagnostic SQL
benchmarks; see the [benchmarking guide](../../docs/workflows/benchmarking.md).
