# A1 and A8: keeping truth out, and keeping two noises apart

## A1: why the tracker must never see truth

A simulator knows everything: where each car really is and when each
measurement was really taken. A real car knows none of that. If the tracker
code can read the truth, even only "which car is this measurement from",
the results can be quietly better than a real system could ever be. That is
called *leakage*.

v0.1 used **oracle association**: the tracker was handed the truth record
and read `truth.target_id` to pick the track. That was declared (ADR-0003)
and fine for testing the filter maths, but the truth object still passed
through the tracker's front door.

What changed:

- `B1Tracker.process(event, target_id)` takes a plain integer. If you pass a
  truth record by mistake it raises `TypeError`.
- The oracle is now one small function outside the tracker,
  `oracle_association(truth)`, which returns `{event key: target id}`.
  T13's `MultiTargetTracker` is the non-oracle replacement: it decides the
  ids itself from detections (gating + Hungarian).
- `tests/test_truth_isolation.py` reads the source code of every tracker
  module and fails if it mentions `TruthRecord`, the oracle module or
  `true_capture_time`. A rule that a test enforces does not depend on anyone
  remembering it.
- Check that nothing else changed: the T10 table regenerates to the same
  digits. A refactor that changes results is not a refactor.

## A8: two reasons an innovation can be big

The innovation is y = z - h(x_pred), the surprise of a measurement. The
filter expects

    E[y y^T] = H P H^T  +  R_sensor  +  R_timing

- H P H^T: our own uncertainty about where the target is.
- R_sensor: how noisy the sensor is (datasheet value).
- R_timing: C1, s^2 J J^T, the extra spread from an uncertain time stamp
  (J = how fast the measurement changes per second of time error).

B2 (Mehra-style adaptive noise) learns a multiplier k from the innovations.
In v0.1 it multiplied everything: R = k (R_sensor + R_timing). Then k mixes
two different questions, "did the sensor get noisier?" and "is the time
stamp worse?". If the camera's noise grows 16x but half of R was timing,
k only needs to grow about 13x to explain the same innovations, so the
reported number is wrong even though tracking error barely changes.

Separated version (`adapt_sensor_noise_only=True`):

    R = k R_sensor + R_timing
    k_sample = (y^T R_sensor^-1 y - trace(R_sensor^-1 (H P H^T + R_timing))) / m

i.e. the timing part is treated as known, like H P H^T, and only the
leftover is blamed on the sensor. Measured: camera noise x4 -> k = 16.0
(true 16) instead of 13.3.

### The catch: you can only learn what you can see

For the lidar, the timing term is about 3.5 times bigger than the lidar's
own noise (lidar is precise, targets are fast). Then the part of y that
tells you about k is small, and each k sample scatters a lot (sd about 11
around a true value of 1). B2 smooths samples and clips k to at least 1, so
the clipped average drifts up to about 1.7 even though the unclipped average
is about 0.6. This is *observability*: a parameter is only estimable when
it has a visible effect on the data. It is part of audit item A7.

## Check yourself

1. Why is "the tracker reads the true target id" a problem even though the
   position estimate never uses the true position?
2. Why does a test that scans source code catch more than a code review?
3. Write down E[y y^T] and say which term each of B2, C1 and C5 touches.
4. Why does k come out too small (13.3 instead of 16) in the mixed version?
5. Why can B2 not learn the lidar's k well at 30 ms jitter and x3 speed?
6. Clipping k at 1 makes the average too high. Why, in one sentence?
