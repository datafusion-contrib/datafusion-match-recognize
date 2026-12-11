# Documentation diagrams

These SVG illustrations are embedded in the root README and the user and
architecture reference pages under `docs/`.

## Visual style

The illustrations use straight connectors and spacious cards, with a white
canvas in light mode and a deep navy canvas in dark mode. Blue identifies row
data, teal identifies matcher or candidate state, and violet identifies
expression evaluation. Labels explain each role without relying on color.
Red marks rejected proposals and failed dependencies.

Edit SVGs directly. Keep labels as `<text>` elements using DejaVu Sans and
DejaVu Sans Mono with system fallbacks so readers can select and copy them.
Each SVG carries its dark palette in a `prefers-color-scheme` media query via
CSS variables with light defaults. After editing, verify labels, values, arrows,
and text clipping in both light and dark themes.

## Illustrations

| Figure | Used in | What it explains |
| --- | --- | --- |
| [Core benchmark summary](benchmarks-core-sf1.svg) | [README](../../README.md#performance) | Relative SF=1 Core p50 runtime (Overall and all 12 workload groups, log scale) for DataFusion, DuckDB, and Trino. |
| [Row-pattern overview](row-pattern-overview.svg) | [README](../../README.md) | `DOWN+ UP+` selects rows 2–5 while keeping row 1 as context. |
| [Complete quickstart](quickstart-matches.svg) | [Getting started](../getting_started.md) | Nine prices produce three matches with start, bottom, and end timestamps. |
| [Overlapping matches](skip-overlap.svg) | [SQL overview](../sql/README.md) | `AFTER MATCH SKIP` decides whether matches overlap. |
| [Temperature alerts](temperature-alerts.svg) | [SQL recipes](../sql/recipes.md) | Three consecutive cold readings produce an alert. |
| [Query lifecycle](query-lifecycle.svg) | [Query lifecycle](../query_lifecycle.md) | Entry points share planning; streams share an immutable program with private state. |
| [Independent execution choices](independent-vm-choices.svg) | [Plans and metrics](../explain.md) | Aggregate storage and predicate evaluation are chosen independently. |
| [Ordered pruning](ordered-pruning.svg) | [Pattern compilation](../planning/patterns.md) | Removing a later subset branch preserves the winning label; removing an earlier one can change it. |
| [Navigation outcomes](navigation-outcomes.svg) | [Match state](../runtime/match_state.md) | Missing history uses a default, while an existing NULL stays NULL. |
| [Selected rows and visible output](match-output-visibility.svg) | [Output](../runtime/output.md) | Excluded rows keep match positions; restart follows the selected path. |
| [Streaming ranges](streaming-ranges.svg) | [Streaming](../runtime/streaming.md) | Batch delivery, SQL partitions, processing, and retained context have different boundaries. |
| [Halo ownership](halo-ownership.svg) | [Parallel matching](../runtime/parallel_matching.md) | Completion rows can be shared while each match start belongs to one core. |
| [Hybrid guards](hybrid-guard.svg) | [Predicates](../runtime/predicates.md) | Local values decide the guard or leave the symbol for a history check. |
| [Cooperative resumption](cooperative-resume.svg) | [Resources](../runtime/resources.md) | Saved work, retained input, and cancellation progress survive a yield. |
