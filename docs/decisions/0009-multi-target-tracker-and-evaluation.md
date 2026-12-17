# ADR-0009: Multi-target tracker design and dev/test protocol

- Status: Accepted
- Date: 2026-12-15
- Task: T13, T13b, T13c

## Context

From T13 on, the tracker must decide which detection belongs to which car
without truth. Settings (grid cell, track confirmation, coasting, gates)
have to be chosen on data, and choosing them on the reported runs would
make the results optimistic.

## Decision

- Tracker: one constant-velocity EKF per track; Mahalanobis gate
  (chi-square, 2 degrees of freedom, 99 %); Hungarian assignment; a second
  round within 3 m for confirmed tracks that got no detection; confirmation
  after 3 hits; deletion after 2 misses (tentative) or 15 (confirmed);
  only tracks with at most one miss are reported. Lidar noise is modelled
  along and across the line of sight.
- Metrics: CLEAR MOT and IDF1 with a 2 m threshold against every car within
  60 m of the pole.
- Protocol: settings are chosen on dev seeds 1, 4 and 5 by a rule written
  before the comparison runs; each test set uses fresh seeds and is scored
  once; used seeds are listed in `src/sentinel_x/seeds.py`.

## Consequences

Test scores are lower than dev scores (lidar detector: 64.7 % dev, 58.4 %
test MOTA), the expected cost of keeping test data out of tuning. Three test
runs per step are a small sample; confidence intervals are open (audit A10).
