# Decision log

Every decision that changes scope, interfaces, the research claims or the
toolchain gets a short Architecture Decision Record (ADR) here, so that
"why did you do it this way?" has a written, dated answer.

How to add one:

1. Copy `0000-template.md` to the next free number, e.g. `0008-short-title.md`.
2. Fill in Context, Decision and Consequences. Keep it under one page.
3. Status is `Proposed` until you decide, then `Accepted`. Never delete an
   ADR: if a later one replaces it, set `Superseded by ADR-00NN`.
4. Add a row to the table below in the same commit.

| ADR | Title | Status | Task |
|-----|-------|--------|------|
| [0001](0001-scope-tiers-and-software-only-core.md) | Scope tiers and a software-only core | Accepted | T00 |
| [0002](0002-python-reference-first.md) | Python reference first, package `sentinel_x` | Accepted | T00 |
| [0003](0003-truth-isolation.md) | Ground truth is isolated from the tracker | Accepted, implementation in T02 | T00 |
| [0004](0004-time-representation.md) | Integer nanoseconds at the schema boundary | Proposed, decide in T02 | T00 |
| [0005](0005-contribution-registry.md) | One registry for contributions C1–C5 and hypotheses H1–H5 | Proposed | T00 |
| [0006](0006-python-and-os-environment.md) | Python 3.12 on Windows, CARLA pinned to 0.9.16 | Accepted | T01 |
| [0007](0007-dependency-pinning.md) | pip with a constraints file per Python version | Accepted | T01 |
