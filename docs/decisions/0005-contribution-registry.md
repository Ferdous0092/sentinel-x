# ADR-0005: One registry for contributions and hypotheses

- Status: Proposed (owner decides)
- Date: 2026-12-14
- Task: T00

## Context

The blueprint defines C1–C5 (C5 = compound-fault benchmark). The README of
the first commit used "C5" for isolating clock faults from noise degradation,
an idea from the 14 December gap analysis that the blueprint does not
mention. Two meanings for one ID will confuse readers, reviewers and a thesis
supervisor.

## Decision (proposed)

Keep the blueprint's IDs. Add the isolation idea as hypothesis H5 under C5.

| ID | Candidate contribution | Hypothesis |
|----|------------------------|------------|
| C1 | Timing-uncertainty-aware tracking | H1: better calibration (NEES/NIS) under timestamp jitter than B3 and B3+κ |
| C2 | Calibrated sensor-quality adaptation | H2: better held-out NLL than innovation-adaptive R |
| C3 | Integrity and warning evaluation | H3: fewer missed/late warnings at a matched false-warning rate |
| C4 | Measured computational timing | H4: overhead within a P95 budget set from a pilot |
| C5 | Compound-fault benchmark | H5: a clock fault can be told apart online from noise degradation, because its residual grows with target velocity and noise does not |

## Consequences

README, plots and later the thesis use these IDs only. Novelty is claimed for
the evaluated scope, not as a world-first algorithm.
