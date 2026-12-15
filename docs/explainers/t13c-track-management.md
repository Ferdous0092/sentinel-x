# T13c: track management, or "what to do when a car disappears"

## The problem in one sentence

Detection says WHERE cars are in one frame; tracking must say WHICH car is
which across frames, also in frames where a car is not detected.

## Three decisions every tracker makes

1. **When is a new track real?** (confirmation) After `confirm_hits`
   detections. Higher = fewer fake tracks from clutter and split cars, but
   slower to show a real new car.
2. **How long to keep a track without detections?** (coasting,
   `max_misses`) Long = it can find its car again after an occlusion. Short
   = it is deleted and the car gets a new ID (an identity switch).
3. **Which tracks to show?** (`report_misses`) A coasting track is a
   guess. If it is shown, it counts as a car; when the guess is wrong, it
   is a ghost.

T13 tied 2 and 3 together: every alive track was shown, so long coasting
meant many ghosts and short coasting meant many switches. T13c separates
them: coast for up to 1.5 s internally, but show a track only if it had a
detection in the last frame (`report_misses=1`).

## The second matching round

Normal matching uses the Mahalanobis distance: "how many standard
deviations apart". After coasting, the prediction can be wrong in a way the
covariance does not expect (the car braked or turned while hidden), so its
own detection falls outside the gate and a new track is born. The second
round gives leftover detections one more chance to join a lost track if
they are within 3 m (plain distance). It runs only AFTER the strict round,
so it cannot steal a detection that matched normally.

This idea (re-using lost tracks with a second, looser association) is
standard in multi-object tracking; it is not new here.

## What tuning showed

The diagnosis said coasting ghosts and lost tracks dominate, and that the
noise settings were fine ("lagging" 0.4 %). The fix moved MOTA by +3.4
points on dev runs. The rest of the gap is cars no sensor on this pole can
see, which is why the next steps add camera and radar.

## Check yourself

1. Why does showing coasting tracks create ghosts?
2. Why can longer coasting REDUCE identity switches?
3. Why is the second round done after the Mahalanobis round, not instead?
4. `report_misses=1` lowered recall slightly. Why?
5. The top five settings differ by less than 0.5 points. What would you
   change in the experiment to tell them apart?
