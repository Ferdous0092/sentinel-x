# T13d: IDF1, or "how long does each car keep its ID?"

## Why MOTA is not enough

MOTA counts three kinds of mistakes per frame: missed cars, ghosts and
identity switches (IDSW). An identity switch counts **once**, at the
moment it happens. So these two trackers get the same MOTA:

* Tracker A: a car switches from track 7 to track 8 in the last frame.
* Tracker B: the same car switches from 7 to 8 halfway through the run.

Both have IDSW = 1, but A gave the car the same ID for 99 % of the time
and B only for 50 %. For anything that uses the ID later (warnings,
"this car has been braking for 2 s", fusion with the camera), B is much
worse. MOTA cannot see that difference. IDF1 can.

## How IDF1 works (Ristani et al., 2016)

1. For every pair (true car, track), count the frames in which they are
   within 2 m of each other.
2. Give every true car AT MOST ONE track for the whole run, and every
   track at most one car, choosing the pairing with the most frames
   together. This is the same Hungarian method the tracker uses, just
   once for the whole run instead of once per frame.
3. IDTP = the frames counted by that best pairing. Frames where a car is
   covered by a "second" track do not count: that track is not its ID.
4. IDF1 = 2 IDTP / (true car-frames + track-frames).

Two parts you can read on their own:

* ID recall IDR = IDTP / true car-frames: how much of each car's time was
  spent on its own main track (misses also lower it).
* ID precision IDP = IDTP / track-frames: how much of the tracks' time
  was spent on their own car (ghosts also lower it).

IDF1 is the harmonic mean of the two, the same way F1 combines precision
and recall.

## Worked example (it is a test in tests/test_mot.py)

One car for 10 frames, track 7 for the first 5, track 8 for the last 5:

* IDSW = 1, MOTA = 1 - 1/10 = 90 %
* best pairing: car with track 7 (or 8): 5 frames, so IDTP = 5
* IDF1 = 2 x 5 / (10 + 10) = 50 %

## Why we add it now

T13c raised MOTA by 4 points on 6 of 6 test runs, but IDSW went up on
4 of 6. There are two possible readings:

* T13c makes more SHORT detours (a car briefly jumps to a neighbour's
  track and back). Then IDSW goes up but IDF1 stays similar or improves,
  because each car still spends most of its time on one track.
* T13c really breaks identities more. Then IDF1 goes down.

`examples/compare_trackers.py` now prints IDF1 for both frozen trackers on
the same runs, so the data decides. This is a measurement, not a tuning
step: no setting is chosen, so it may run on the test runs.

## What it does not tell you

* It still uses the 2 m threshold, so a track that follows a car 2.5 m
  behind counts as wrong for both MOTA and IDF1.
* It says nothing about latency or position error (that is MOTP).
* HOTA (Luiten et al., 2021) is a newer metric that balances detection
  and identity more evenly. IDF1 is simpler and widely reported, so we
  start with it.

## How to defend it in an interview

"MOTA is dominated by detection errors and counts an identity switch only
once. IDF1 finds the best one-to-one pairing of true objects and tracks
over the whole sequence and measures the share of frames on that pairing,
so it rewards keeping the same ID for a long time."
