# T13c tracker tuning (dev runs only)

Generated with `examples/tune_tracker.py` on 2026-12-15 on the DEV
recordings run1, run4, run5 (seeds 1, 4, 5; Town10HD_Opt, 30 vehicles,
static 4 m pole, 30 s). Detector fixed at the T13b defaults (road height
-0.60 m measured from the empty run), so every row sees the same detections.
Test runs of earlier steps (seeds 2, 3, 7, 8, 9) were not used.

## Why

`examples/diagnose_tracker.py` on the dev runs with the T13b tracker:

* tracker ghosts: 57 % coasting tracks (no detection, drifting), 25 % fed by
  a detector ghost, 18 % a second track on a car, 0.4 % lagging (so the
  tracker's noise settings were NOT the problem);
* identity switches: 40 % old track deleted during a detection gap, 38 % a
  new track took the car while the old one was coasting, 21 % lost while
  detected; only 28 % with the car stopped and 35 % with a neighbour within
  8 m (the "queues" guess was wrong);
* 261 confirmed tracks for 90 cars, 60 % of them shorter than 2 s.

## Result

| Setting | run1 | run4 | run5 | mean MOTA |
|---|---|---|---|---|
| T13b tracker | 76.8 % | 63.3 % | 53.9 % | 64.7 % |
| report fresh only (R1) | 76.6 % | 66.7 % | 56.3 % | 66.5 % |
| R1 + coast 15 | 76.5 % | 64.9 % | 55.7 % | 65.7 % |
| **R1 + coast 15 + second gate 3 m (chosen)** | **79.4 %** | **68.3 %** | **56.8 %** | **68.1 %** |
| R1 + coast 20 + second gate 4 m | 79.3 % | 68.2 % | 56.5 % | 68.0 % |
| R1 + coast 15 + 2nd 3 m + confirm 4 | 78.7 % | 68.1 % | 56.2 % | 67.7 % |
| R1 + coast 15 + 2nd 3 m + q 3 | 79.1 % | 67.8 % | 56.4 % | 67.8 % |
| R0 + coast 15 + second gate 3 m | 75.6 % | 66.9 % | 56.0 % | 66.2 % |

Chosen vs T13b tracker, per run: ghosts per frame 0.94 -> 0.39, 1.87 -> 1.07,
1.16 -> 0.58; identity switches 49 -> 41, 50 -> 43, 39 -> 52; confirmed
tracks 85 -> 52, 108 -> 71, 68 -> 55; recall (all cars) 84.9 -> 83.2 %,
77.8 -> 77.0 %, 61.4 -> 61.2 %.

## Decision and caveats

* Rule fixed before the sweep: highest mean dev MOTA. Chosen:
  `report_misses=1, max_misses=15, second_gate_m=3.0` (now the defaults).
* Gain is +3.4 points, much smaller than the detector fix (+33). The top
  five rows are within 0.4 points of each other: noise level. "confirm 4"
  has far fewer identity switches (28/28/45) at 0.4 points lower MOTA; worth
  remembering if identity matters more than MOTA.
* Identity switches went UP on run5 (39 -> 52): reporting only fresh tracks
  hides and re-shows tracks, which the CLEAR MOT pairing can count as a
  switch.
* What remains is mostly missed cars (recall 61 to 83 % of ALL cars within
  60 m, including cars hidden behind buildings or other cars). A lidar on
  one pole cannot see those; more sensors (camera T14, radar T15) can.
* Selected on dev data: expect the test score to be lower. Test seeds:
  10, 11, 12.

## Test result (scored once, 2026-12-15)

Fresh recordings run10, run11, run12 (seeds 10, 11, 12), recorded after the
setting was fixed (main at `a5357e1`), scored once with `examples/carla_mot.py`:
MOTA 54.4 %, 59.3 %, 69.0 % (mean 60.9 %, sd 7.5).

Runs differ more from each other than the change being measured, so the
effect of the tracker change is measured PAIRED: both frozen trackers on
the same detections of all six test runs (`examples/compare_trackers.py`;
nothing is selected from this table).

| Test run | MOTA T13b -> T13c | Ghosts per frame | Identity switches |
|---|---|---|---|
| run7 | 61.0 -> 65.1 % (+4.1) | 2.97 -> 2.15 | 60 -> 79 |
| run8 | 56.2 -> 59.7 % (+3.5) | 1.89 -> 1.17 | 66 -> 74 |
| run9 | 58.1 -> 60.7 % (+2.5) | 2.77 -> 2.11 | 55 -> 52 |
| run10 | 50.1 -> 54.4 % (+4.3) | 3.41 -> 2.56 | 50 -> 78 |
| run11 | 50.9 -> 59.3 % (+8.4) | 3.96 -> 2.80 | 65 -> 63 |
| run12 | 67.6 -> 69.0 % (+1.4) | 2.04 -> 1.52 | 62 -> 73 |
| **mean** | **+4.0 points (6 of 6 better)** | lower in 6 of 6 | higher in 4 of 6 |

* The dev gain (+3.4) held on test (+4.0), on every run.
* Trade-off: fewer ghosts and far fewer tracks, but MORE identity switches
  on 4 of 6 runs. Likely causes, not yet measured: hiding and re-showing
  a coasting track (counted as a switch by CLEAR MOT) and the 3 m second
  round handing a lost track to a neighbouring car. "confirm 4" had far
  fewer switches on dev; identity-focused metrics (IDF1, HOTA) would judge
  this better than MOTA.
* Test runs have more detector ghosts (1.4 to 2.3 per frame) than dev runs.
* Simulation only: one map, one pole, 30 s runs.
