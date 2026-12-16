# T15a: finding moving cars in the radar with Doppler

## What the radar gives us

CARLA's `sensor.other.radar` on the pole (60 deg wide, 10 deg tall, pitch
-5 deg) sends about 300 rays per tick. Each return has:

- a **range** (distance along the ray),
- two **angles** (azimuth = left/right, altitude = up/down),
- a **radial velocity** (Doppler): how fast the surface moves towards or
  away from the radar, along the line of sight.

From range and angles we get a 3-D point (`radar_to_cartesian`, T11), then
move it into the rig frame with the radar's pose (`to_rig`).

## Why the raw radar looked useless (T12)

About 280 returns per frame came back even with zero cars: the road surface,
kerbs, buildings and trees. Positions alone cannot tell a car from the road.

## The trick: the pole does not move

The radar is fixed. Everything static (road, buildings, parked cars) has a
radial velocity of exactly **0**. A moving car has a non-zero radial
velocity unless it drives exactly sideways across the line of sight.

So the detector is four steps (`sentinel_x.radar_detection.detect_moving`):

1. keep returns with `|v| >= 0.5 m/s`,
2. keep returns within 60 m and at least 0.2 m above the road,
3. group returns that are within 2.5 m of each other AND whose speeds differ
   by at most 1.5 m/s (single-linkage clustering: A-B close and B-C close
   puts A, B, C in one group, even if A and C are far apart),
4. one detection per group: mean x, y, median speed, number of returns.

Step 3 uses speed as well as position, so two cars side by side driving in
opposite directions are not merged.

## Radial velocity in one formula

Target position p = (x, y) relative to the radar, velocity u = (vx, vy):

    range r = |p|
    radial velocity  dr/dt = (p . u) / |p| = (x vx + y vy) / r

It only measures the part of the speed along the line of sight. A car
crossing straight in front of the radar has dr/dt = 0 and is invisible to
the Doppler filter. This formula is also the measurement model we will add
to the EKF in T15b.

## Sign convention: checked, not assumed

Some radars report "towards me" as positive, others as negative.
`examples/radar_detections.py` compares `+v` and `-v` against the true range
rate of the matched car and prints which one fits. T15b uses that sign.

## Known blind spots (by design)

- **Stopped cars** (red lights, queues): zero Doppler, filtered out like the
  road. The lidar still sees them, so the radar is a helper, not a
  replacement.
- **Near cars under the beam**: the beam starts 4 m up and points 5 deg
  down with 10 deg height, so the closest few metres are partly missed.
- **Cars crossing at right angles**: zero radial velocity, see above.
- **Only the front 60 deg** is covered (one radar).

## How it is scored

`examples/radar_detections.py` (dev runs only, refuses seeds 2, 3, 7-18):

1. **Clutter**: moving returns on the empty-street run (should be about 0).
2. Every 2nd tick: true cars that are moving (>= 0.5 m/s), within 60 m and
   inside the radar's field of view, paired with radar detections by the
   Hungarian method within 3 m.
3. Prints recall per distance band, precision, position error along and
   across the line of sight, the velocity sign and the range-rate error.

## Interview questions you should be able to answer

- Why does a static sensor make Doppler filtering so easy? (Static world =
  zero radial velocity.) What changes on a moving car? (You must subtract
  the ego motion first: the static world then has v = -ego speed projected
  on each ray.)
- Why can't radar alone track a stopped car here?
- What does the radar measure that the lidar cannot? (Speed along the line
  of sight, in one frame, without differencing positions.)

# T15b: using the radar speed in the tracker

T15a showed that the radar measures speed very well (0.34 m/s) but position
badly (1-1.5 m) and misses most cars. So the radar does **not** start
tracks. It only gives existing lidar tracks one extra number: their range
rate (`sentinel_x.radar_tracking.radar_update`).

## The measurement model

Track state x = [px, py, vx, vy], radar at s. With d = (px, py) - s and
r = |d|:

    h(x) = (d . v) / r          expected range rate

h is not linear in the state (it divides by the distance), so the EKF uses
its Jacobian, the slope of h for each state entry:

    dh/dv = d / r                          (the line-of-sight direction)
    dh/dp = (v - h d / r) / r              (turning the line of sight)

The test `test_range_rate_and_jacobian` checks the Jacobian against small
numeric steps (finite differences), the standard way to catch a wrong sign.

## What one radar update can and cannot do

It measures only the speed ALONG the line of sight. After a radar update
the tracker knows that component well, but the sideways speed still comes
from the lidar positions. For cars driving towards or away from the pole
(most cars in front of it) that is the main component.

## Pairing radar detections with tracks

A detection must fit a track in position AND speed: one 3-D Mahalanobis
distance with position noise 1.2 m along / 1.5 m across the line of sight
(the T15a errors; detections are first moved 1.3 m outwards to correct the
bias) and speed noise 0.35 m/s. Gate: chi-square, 3 degrees of freedom,
99 % (11.34). Then the Hungarian method. Only the speed is used in the
update; the position was only for pairing.

## How it is judged

`examples/radar_tracking.py` adds a new number: the **velocity error** of
the reported tracks against the true car velocity (RMSE, m/s). The rule is
written in the script before any run: the radar is used only if it lowers
the mean dev velocity error without lowering mean dev MOTA by more than 0.5
points; then the test seeds 16-18 are scored once.

## Interview questions

- Why is the radar update non-linear, and what is the Jacobian here?
- Why not use the radar position too? (Its noise is 3-5 times the lidar's;
  it would pull tracks towards the near face of the car.)
- What can range rate not tell you? (The sideways speed.)
