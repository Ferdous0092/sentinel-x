# T13 explained: tracking many cars without being told who is who

Code: `src/sentinel_x/mot.py`, `src/sentinel_x/association.py`,
`examples/carla_mot.py`. Read this next to the code; every section names
the function it explains.

## 1. The problem

Each lidar frame (10 times a second) gives a list of detections: positions
(x, y), nothing else. The tracker keeps a list of tracks, each one an EKF
from T04 with state [x, y, vx, vy] and covariance P. Every frame it must
decide **which detection belongs to which track**, which detections are new
cars, and which tracks have disappeared. Until T12 the simulator simply told
the tracker the answer (the "oracle"); a real system never knows it.

Ground truth is used **only** by the example script to score the result. The
tracker (`MultiTargetTracker.step`) receives a time and an array of
positions, and nothing else.

## 2. Predict first (`predict` from T04)

Before comparing, every track is moved to the frame's time with the
constant-velocity model. Its uncertainty P grows, more for tracks that have
not been updated for a while.

## 3. How far is a detection from a track? Mahalanobis distance

The plain distance (metres) ignores uncertainty: 1 m is a lot for a track we
know to 10 cm, and nothing for a track we lost a second ago. The
Mahalanobis distance measures it in "standard deviations":

    y   = z - H x          innovation: detection minus predicted position
    S   = H P H^T + R      how uncertain that difference is (track + sensor)
    d^2 = y^T S^-1 y

If the detection really comes from that track, y is Gaussian with covariance
S, and d^2 follows a **chi-square distribution with 2 degrees of freedom**
(2 because a position has 2 numbers). For that distribution, 99 % of values
are below 9.21. So a pair with d^2 > 9.21 is called impossible and is
**gated out** (`MotConfig.gate`). A genuine pair is wrongly rejected only
1 % of the time.

Interview line: *"I gate with the Mahalanobis distance against a
chi-square threshold, so the gate automatically widens for uncertain tracks
and narrows for well-known ones."*

## 4. Who gets which detection? The Hungarian algorithm

Put all d^2 into a cost matrix: rows = tracks, columns = detections, `inf`
where gated out. We want one-to-one pairs with the **smallest total cost**.

Why not just "each track takes its nearest detection"? Because two tracks
can want the same detection. Greedy can be badly wrong; the test
`test_hungarian_beats_greedy` has the classic case: costs [[1, 2], [2, 10]].
Greedy takes the 1 first and is then forced into the 10 (total 11); the
optimum is 2 + 2 = 4.

The Hungarian algorithm (Kuhn 1955, Munkres 1957) finds the optimum in
O(n^3). Idea in one paragraph: it keeps a "price" (potential) for every row
and column so that the reduced costs `c[i,j] - u[i] - v[j]` are never
negative. A pair with reduced cost 0 is "tight". It adds rows one by one,
searches the cheapest path of tight pairs that frees a column (a shortest
augmenting path), and raises prices just enough to make the next pair tight.
When every row is placed using only tight pairs, no other assignment can be
cheaper. `association.hungarian` is written out in numpy and checked against
brute force on 150 random matrices (`test_hungarian_matches_brute_force`).

Forbidden pairs are replaced by a huge cost, so the algorithm first
maximises the number of allowed pairs and then minimises their cost.

## 5. Track life cycle (track management)

* **Birth.** A detection that no track wanted starts a **tentative** track
  at that position with zero velocity and a large velocity uncertainty
  (10 m/s).
* **Confirmation.** After 3 hits it becomes **confirmed**. Only confirmed
  tracks are reported. A single false detection rarely appears 3 times in
  the same place, so this suppresses ghosts (`test_clutter_alone_...`).
* **Death.** A tentative track dies after 2 misses. A confirmed track
  **coasts** (keeps predicting) for up to 5 missed frames, 0.5 s, which
  bridges short occlusions, and is then deleted.

This is the standard "M-of-N" logic in simplified form. Trade-off: higher
confirmation → fewer ghosts but later reporting; longer coasting → fewer
broken tracks but more ghosts after a car really leaves.

## 6. Lidar noise is not a circle (`MultiTargetTracker.measurement`)

T12 measured the lidar's errors: along the line of sight (radial) about
0.34–0.52 m with a bias of −0.2 to −0.7 m (the lidar sees only the near side
of the car), sideways only 0.08–0.35 m. So R is built in the radial/sideways
frame and rotated to x/y:

    u   = z / |z|                     unit vector from the pole to the car
    Rot = [[u_x, -u_y], [u_y, u_x]]
    R   = Rot · diag(σ_radial², σ_sideways²) · Rotᵀ

and the bias is corrected by moving the detection 0.4 m outwards:
`z + 0.4 u`. (Test: `test_measurement_noise_is_wider_along_the_line_of_sight`.)
Honest caveat: 0.4 m and the sigmas come from the same recording that is
then scored, so this is calibration on the test data (audit item A10/A3:
calibrate on one recording, score on another).

## 7. Scoring: CLEAR MOT (`ClearMot`)

Per frame, true cars and confirmed tracks are matched one-to-one within 2 m
(Hungarian again, on plain distance; a car keeps last frame's track if it is
still close). Then over the whole run:

* **FN** missed cars, **FP** ghost tracks, **IDSW** identity switches (a car's
  track number changed);
* **MOTA** = 1 − (FN + FP + IDSW) / number of true car-frames. 100 % is
  perfect; it can go negative when ghosts outnumber cars;
* **MOTP** = mean distance of matched pairs (metres): how precise.

Reference: K. Bernardin, R. Stiefelhagen, "Evaluating multiple object
tracking performance: the CLEAR MOT metrics", EURASIP J. Image and Video
Processing, 2008, doi:10.1155/2008/246309. Hungarian method:
H. W. Kuhn, Naval Research Logistics Quarterly, 1955; J. Munkres, J. SIAM, 1957.

The example also scores the detector alone (no identities, no coasting), so
you can see what tracking adds: recall should go **up** (coasting fills
missed frames), ghosts **down** (confirmation), at the price of a short delay
before a new car is reported.

## 8. What this does not do yet

* Only lidar; camera and radar come in T14–T16.
* No explicit occlusion reasoning: a car hidden for more than 0.5 s gets a
  new track number when it reappears (counted as fragmentation, not IDSW).
* Constant-velocity model; turning cars rely on process noise q = 1.0.
* One recording, 30 s: numbers are preliminary (audit A10).

## Check yourself

1. Why does the gate get wider for a track that was not updated for 0.4 s?
2. What does d² = 9.21 mean in words?
3. Give a 2×2 cost matrix where greedy matching is wrong.
4. Why do we need tentative tracks at all?
5. Why is lidar noise larger radially than sideways?
6. MOTA is 70 %. Name three different things that could make it lower.
