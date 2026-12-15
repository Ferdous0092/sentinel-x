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
