# T13b lidar detector tuning (dev runs only)

Generated with `examples/tune_detector.py` on 2026-12-15, on the dev
recordings run1 (seed 1), run4 (seed 4) and run5 (seed 5): Town10HD_Opt,
30 autopilot vehicles, static 4 m pole at spawn point 0, 30 s, lidar at 10 Hz.
CARLA recordings are not in the repository (`data/` is ignored); they are
re-made with `scripts/carla_record_sensors.py --seed N`.

run2 and run3 (seeds 2 and 3) were the test set of T13 v1 and were not used
here. The chosen setting is scored once on fresh test runs (seeds 7 to 9).

## Why

`examples/diagnose_ghosts.py` on the dev runs with the T13 detector:
4.2 missed visible cars and 1.0 ghost per frame. 63 % of the misses were
"too low": the road is 0.60 m below the rig origin, so every height limit
was 0.6 m too high. Ghosts: 60 % off-centre (buses and trucks longer than
7.5 m, only partial views passed), 40 % split cars; merged cars 0, clutter
0.2 %.

## Result

MOTA, ghosts per frame and identity switches are for the tracker; recall is
the detector's, on visible cars (5+ points 0.3 to 2.5 m above the road inside
the true box). G = heights measured from the road (`ground_z` from the empty
recording).

| Setting | run1 MOTA | run4 MOTA | run5 MOTA | mean MOTA |
|---|---|---|---|---|
| T13 (cell 0.5, L 7.5, no ground fix) | 39.2 % | 31.6 % | 23.3 % | 31.4 % |
| round-1 best (h 0.5, p 3, L 14, cell 0.75, no ground fix) | 65.4 % | 56.4 % | 51.6 % | 57.8 % |
| G | 53.3 % | 43.3 % | 43.1 % | 46.6 % |
| G + cell 0.75 | 72.4 % | 58.4 % | 53.6 % | 61.5 % |
| G + cell 0.75 + L 14 | 72.4 % | 62.7 % | 53.6 % | 62.9 % |
| **G + cell 0.75 + L 14 + p 3 (chosen)** | **76.8 %** | **63.3 %** | **53.9 %** | **64.7 %** |
| G + cell 1.0 + L 14 | 74.5 % | 65.8 % | 52.6 % | 64.3 % |
| G + cell 1.0 + L 14 + background cell 0.5 | 74.4 % | 65.9 % | 52.6 % | 64.3 % |
| G + cell 1.25 + L 14 + background cell 0.5 | 69.0 % | 38.9 % | 44.4 % | 50.8 % |

Chosen setting, per run (recall / ghosts per frame / identity switches):
run1 91.2 % / 0.94 / 49, run4 90.6 % / 1.87 / 50, run5 79.0 % / 1.16 / 39.

## Decision and caveats

* Rule fixed before the last sweep: highest mean dev MOTA wins. That is
  `cell 0.75, max_length 14, min_points 3` with the ground fix (now the
  defaults; `ground_z` is measured per recording by the example scripts).
* The top two settings differ by 0.4 points on three runs: that is within
  run-to-run noise. The chosen one finds more cars but makes more ghosts
  and identity switches than cell 1.0 (49/50/39 vs 28/26/16 switches).
* Selected on dev data, so these numbers are optimistic. Only the score on
  the untouched test runs counts.
* The tracker's lidar noise and bias (`MotConfig.radial_std`,
  `sideways_std`, `radial_bias`) were measured with the old detector (T12)
  and are not re-fitted yet.
* Simulated CARLA data, one map, one pole position, 30 s per run.

## Test result (scored once, 2026-12-15)

Fresh recordings run7, run8, run9 (seeds 7, 8, 9), recorded after the
setting was fixed (main at `1f2e517`), each scored once with
`examples/carla_mot.py`. Nothing was changed after seeing them.

| Test run | MOTA | Recall, visible (detector / tracker) | Ghosts per frame (detector / tracker) | IDSW | Tracks for 30 cars | MOTP |
|---|---|---|---|---|---|---|
| run7 | 61.0 % | 92.7 % / 93.4 % | 1.73 / 2.97 | 60 | 109 | 0.44 m |
| run8 | 56.2 % | 78.3 % / 80.3 % | 1.01 / 1.89 | 66 | 116 | 0.54 m |
| run9 | 58.1 % | 88.3 % / 92.0 % | 2.08 / 2.77 | 55 | 104 | 0.62 m |
| **mean (sd)** | **58.4 % (2.4)** | | | | | |

* Dev mean was 64.7 %, test mean 58.4 %: about 6 points of dev optimism,
  as expected after choosing among 9 settings on 3 runs.
* T13 v1 scored 7 % and 31 % on its own test runs (seeds 2, 3). Different
  seeds, so this is not a paired comparison.
* What is left is mostly the tracker: ghosts per frame rise from 1.0-2.1
  (detector) to 1.9-3.0 (tracker), and it starts 104 to 116 tracks for 30
  cars, with 55 to 66 identity switches. (A first guess blamed stopped
  queues at junctions; the T13c diagnosis showed only 28 % of switches
  happen with the car stopped.) Its noise and bias settings still come from
  the T12 detector. Next step: re-fit and tune the tracker on the dev runs,
  then test on new seeds (10 to 12).
* Three 30 s runs on one map from one pole: this is a simulation result,
  not a real-world performance claim.
