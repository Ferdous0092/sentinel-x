# T13d: identity metric (IDF1) for the T13b and T13c trackers

Measurement only: no setting was chosen from these numbers. Both trackers
were frozen before test seeds 7-12 were recorded. Simulation (CARLA
0.9.16, Town10HD_Opt, one 4 m lidar pole, 30 cars); 2 m match threshold.

Dev run 1 (seed 1), T13c tracker: MOTA 79.4 %, IDSW 41, IDF1 72.4 %
(ID recall 67.4 %, ID precision 78.3 %).

Paired, same detections (`examples/compare_trackers.py`):

| run | T13b MOTA | T13b IDSW | T13b IDF1 | T13c MOTA | T13c IDSW | T13c IDF1 | IDF1 change |
|---|---|---|---|---|---|---|---|
| run7  | 61.0 % | 60 | 65.0 % | 65.1 % | 79 | 70.8 % | +5.8 |
| run8  | 56.2 % | 66 | 51.4 % | 59.7 % | 74 | 61.9 % | +10.5 |
| run9  | 58.1 % | 55 | 60.1 % | 60.7 % | 52 | 72.4 % | +12.3 |
| run10 | 50.1 % | 50 | 54.8 % | 54.4 % | 78 | 61.9 % | +7.1 |
| run11 | 50.9 % | 65 | 57.2 % | 59.3 % | 63 | 65.5 % | +8.3 |
| run12 | 67.6 % | 62 | 60.3 % | 69.0 % | 73 | 73.0 % | +12.7 |

Mean paired change T13c - T13b: MOTA +4.0 points (6 of 6 runs better),
IDF1 +9.4 points (min +5.8, max +12.7, 6 of 6 runs better).

## Reading

T13c has MORE identity switches on 4 of 6 runs but a clearly HIGHER IDF1
on all 6. So the extra switches are mostly short detours: cars spend a
larger share of their time on one main track than with T13b. Counting
IDSW alone gave the wrong impression.

## Limits

* Six runs from one pole position in one town; not a real-world result.
* IDF1 near 60-73 % still means about a third of car-frames are not on
  the car's main track; identity remains the tracker's weak spot.
* Same 2 m threshold as MOTA; HOTA not computed.
