# T13b: finding why the detector failed, and tuning it on dev runs

## 1. Measure the cause before fixing anything

The held-out runs were much worse than run1 (MOTA 7 % and 31 % vs 39 %).
Guessing ("cars in queues get merged") was wrong: the diagnosis script
counted **zero** merged cars. `examples/diagnose_ghosts.py` repeats the
detector's steps, compares every cluster with the true boxes and gives each
mistake one cause. The biggest cause (63 % of misses) was one nobody had
guessed: "too low".

## 2. A reference frame bug: where is z = 0?

Every height limit (keep points 0.3 to 2.5 m, object at least 0.8 m tall)
assumed the road is at z = 0 in the rig frame. It is not: the rig origin is
the spawn point, which CARLA places about 0.6 m above the road. So a 1.5 m
car only reached 0.9 m in the rig frame, and the lower 0.9 m of every car
was cut away. Fix: measure the road height from the empty-street recording
(the 5th percentile of z between 6 and 20 m is road) and subtract it before
every height test. Every frame and origin is now checked with a measurement.

## 3. Grid cell size: how far apart can two points be and still be one car?

Clusters are occupied grid squares that touch, also diagonally. With
0.5 m squares, a gap of about 0.5 to 1 m in the points (a window, a shadow,
the gap between cab and trailer) splits a car into two detections: one
ghost and often an identity switch. Bigger squares join the pieces, but too
big (1.25 m) merges neighbouring cars and recall collapses. 0.75 to 1.0 m
works best here.

## 4. Dev and test data

Tuning on the reported data inflates the result: the chosen setting is
whatever happened to work on those runs. So:

* **dev runs** (1, 4, 5): used for diagnosis and tuning, any number of times;
* **test runs** (7, 8, 9, recorded after the setting is fixed): scored once.

run2/run3 were already used to test T13 v1, so they cannot test v2.

## 5. The selection rule is fixed before the sweep

"Highest mean MOTA wins" was written down before the last sweep. The
winner beat the runner-up by 0.4 points, which is noise; picking the one
preferred afterwards would be a hidden extra tuning step.
