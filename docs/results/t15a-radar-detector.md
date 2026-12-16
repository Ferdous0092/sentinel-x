# T15a results: Doppler radar detector (dev runs only)

Command (project venv, no CARLA needed):

    python examples/radar_detections.py data/carla/c4/background \
        data/carla/c4/run1 data/carla/c4/run4 data/carla/c4/run5

Detector defaults: |v| >= 0.5 m/s, range <= 60 m, >= 0.2 m above the road,
single-linkage groups (2.5 m and 1.5 m/s). Truth: moving cars (>= 0.5 m/s)
within 60 m and inside the radar's 60 deg view, paired within 3 m
(Hungarian), every 2nd tick.

| Quantity | Value |
|---|---|
| Returns per frame, empty street | 282 |
| ... of them "moving" | 0.00 |
| Detections per frame (3 runs, 900 frames) | 0.62 |
| Recall 0-15 m | 5.7 % (9/158) |
| Recall 15-30 m | 11.7 % (43/367) |
| Recall 30-60 m | 29.8 % (125/420) |
| Recall, all | 18.7 % |
| Precision | 31.6 % |
| Position error along line of sight | mean -1.27 m, std 1.10 m |
| Position error across line of sight | mean +0.29 m, std 1.42 m |
| CARLA velocity sign | v = +d(range)/dt (median error 0.03 m/s vs 15.67 with -) |
| Range-rate error | mean +0.03 m/s, std 0.34 m/s |

## What this means

- **The Doppler filter removes all clutter.** 282 returns per frame on the
  empty street, none of them moving: the static-pole argument holds.
- **The speed is excellent, the position is poor.** Range rate is accurate
  to 0.34 m/s; position is off by 1-1.5 m and biased 1.3 m towards the radar
  (it sees the near face of the car, the truth is the car's centre).
  So the radar is worth using for **speed**, not for position.
- **Detection is weak**, worst near the pole. The beam is 10 deg tall,
  pointing 5 deg down from 4 m: its lower edge (-10 deg) only reaches 1.5 m
  height (car roof) at about 14 m, so close cars are mostly under the beam.
  Further out, the ~300 random rays per tick hit a car only sometimes.
- **Precision 31.6 %** does not come from clutter (that is zero). It comes
  from detections on real cars that the 3 m pairing does not accept (one car
  split into several groups, long vehicles, the 1.3 m bias) or cars outside
  the scored set. Not diagnosed further here.
- **Sign convention:** CARLA reports positive velocity for cars moving away
  from the radar. T15b uses v = +d(range)/dt.

These are dev numbers from one mounting (pitch -5 deg, 6000 points/s). No
claim about real radars.
