# T13b: finding why the detector failed, and tuning it honestly

## 1. Measure the cause before fixing anything

The held-out runs were much worse than run1 (MOTA 7 % and 31 % vs 39 %).
Guessing ("cars in queues get merged") was wrong: the diagnosis script
counted **zero** merged cars. `examples/diagnose_ghosts.py` repeats the
detector's steps, compares every cluster with the true boxes and gives each
mistake ONE cause. The biggest cause (63 % of misses) was one nobody had
guessed: "too low".

## 2. A reference frame bug: where is z = 0?

Every height limit (keep points 0.3 to 2.5 m, object at least 0.8 m tall)
assumed the road is at z = 0 in the rig frame. It is not: the rig origin is
the spawn point, which CARLA places about 0.6 m above the road. So a 1.5 m
car only reached 0.9 m in the rig frame, and the lower 0.9 m of every car
was cut away. Fix: measure the road height from the empty-street recording
(the 5th percentile of z between 6 and 20 m is road) and subtract it before
every height test. Lesson: check every frame and origin with a measurement,
never assume it.

## 3. Grid cell size: how far apart can two points be and still be one car?

Clusters are occupied grid squares that touch, also diagonally. With
0.5 m squares, a gap of about 0.5 to 1 m in the points (a window, a shadow,
the gap between cab and trailer) splits a car into two detections: one
ghost and often an identity switch. Bigger squares join the pieces, but too
big (1.25 m) merges neighbouring cars and recall collapses. 0.75 to 1.0 m
is the sweet spot here.

## 4. Dev and test data

Tuning on the data you report is cheating without meaning to: you pick
whatever happens to work on those runs. So:

* **dev runs** (1, 4, 5): look at them as often as you like, tune on them;
* **test runs** (7, 8, 9, recorded after the setting is fixed): run ONCE.

run2/run3 were already used to test T13 v1, so they cannot test v2.

## 5. Decide the rule before you see the numbers

"Highest mean MOTA wins" was written down before the last sweep. The
winner beat the runner-up by 0.4 points, which is noise; picking the one
you like better afterwards would be a hidden extra tuning step.

## Check yourself

1. Why did a 0.6 m offset in z cause misses but almost no ghosts?
2. Why is the 5th percentile, not the minimum, used to find the road?
3. What happens to a 12 m bus with `max_length` 7.5? Why does that create
   both a miss and a ghost?
4. Why does a bigger grid cell reduce identity switches?
5. Why can run2 and run3 no longer be used as test data?
6. The top two settings differ by 0.4 points. What would you need to show
   that one is really better?
