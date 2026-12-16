# T15b results: radar range rate in the lidar tracker

Script: `examples/radar_tracking.py`. Same lidar detector (T13b) and tracker
(T13c) in every row; the radar only adds a range-rate update to existing
tracks (`sentinel_x.radar_tracking`). "v all" / "v view" = RMS error of the
reported track velocity against the true car velocity (m/s), for all matched
cars / for cars inside the radar's 60 deg view.

Rule written before running: a radar row passes if its mean dev velocity
RMSE (all) is lower than the baseline and its mean dev MOTA is at most 0.5
points lower; the lower velocity RMSE wins, within 5 % the 10 Hz row wins.
Then winner and baseline once on fresh test seeds 16-18.

## Dev (c4 runs 1, 4, 5)

| Row | MOTA | IDF1 | IDSW | v all | v view |
|---|---|---|---|---|---|
| lidar only | 68.1 % | 66.6 % | 45.3 | 1.33 | 1.60 |
| + radar 10 Hz | 68.3 % | 67.1 % | 46.7 | 1.32 | 1.48 |
| + radar 20 Hz | 68.2 % | 67.0 % | 46.7 | 1.32 | 1.48 |

Per run, v view (lidar only -> radar 10 Hz): 1.92 -> 1.91, 2.15 -> 1.85,
0.73 -> 0.67. Radar updates per frame at 10 Hz: 0.69 / 0.52 / 0.19.

Decision by the rule: **radar 10 Hz** (passes; 20 Hz is no better).

## Test (c4 seeds 16, 17, 18; run once, now spent)

| Row | MOTA | IDF1 | IDSW | v all | v view |
|---|---|---|---|---|---|
| lidar only | 53.2 % | 64.1 % | 62.0 | 1.48 | 1.96 |
| + radar 10 Hz | 53.4 % | 64.6 % | 60.0 | 1.42 | 1.45 |
| + radar 20 Hz | 53.4 % | 64.6 % | 60.7 | 1.42 | 1.47 |

Per run (lidar only -> radar 10 Hz):

| Seed | MOTA | IDF1 | IDSW | v all | v view | radar updates/frame |
|---|---|---|---|---|---|---|
| 16 | 49.3 -> 49.7 | 63.1 -> 63.1 | 53 -> 55 | 1.48 -> 1.45 | 1.73 -> 1.28 | 0.78 |
| 17 | 50.2 -> 49.9 | 62.1 -> 62.2 | 55 -> 52 | 1.48 -> 1.42 | 1.98 -> 1.43 | 0.65 |
| 18 | 59.9 -> 60.4 | 67.2 -> 68.6 | 78 -> 73 | 1.47 -> 1.39 | 2.15 -> 1.66 | 0.66 |

## What this shows

- **Velocity of cars in the radar's view: -26 % on the test seeds** (1.96 ->
  1.45 m/s), lower on all 3 runs (-23 to -28 %). On dev it was -8 %, so the
  test gain is larger than the dev gain; with 3 + 3 runs we cannot say
  whether that is a real difference between the seeds or chance.
- **Velocity of all cars: -4 %** (1.48 -> 1.42 m/s), lower on all 3 runs.
  Small because the radar covers only the front 60 deg and updates fewer
  than one track per frame.
- **MOTA / IDF1 / IDSW: unchanged** within noise (+0.2, +0.5, -2). The radar
  update changes speed, not position, so this was expected; it is a check
  that it does not hurt.
- **Test MOTA (53 %) is lower than on earlier test seeds 10-12 (61 %).**
  Same pipeline; the traffic differs per seed. Another reason to report
  results over several seeds and not one number.
- No claim beyond this simulation: one CARLA town, one pole, one radar
  setting (pitch -5 deg, 6000 points/s), 3 dev + 3 test runs.
