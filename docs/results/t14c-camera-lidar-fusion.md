# T14c: camera-lidar fusion before the tracker (dev runs)

Same lidar detector (T13b), same tracker (T13c), same YOLOX-S (T14b); only
the input to the tracker changes. Dev runs c4/run1, run4, run5 (seeds 1, 4,
5; four cameras). Script: `examples/fuse_detections.py`. Rule written in the
script before running: highest mean MOTA wins; a simpler row within 0.5
points wins instead.

| row | run1 MOTA | run4 MOTA | run5 MOTA | mean MOTA | mean IDF1 | mean IDSW | mean recall | ghosts/frame |
|---|---|---|---|---|---|---|---|---|
| lidar only (T13c) | 79.4 % | 68.3 % | 56.8 % | 68.1 % | 66.6 % | 45.3 | 73.8 % | 0.68 |
| fused, labels | 79.4 % | 68.3 % | 56.8 % | 68.1 % | 66.6 % | 45.3 | 73.8 % | 0.68 |
| + camera-only | 81.0 % | 69.4 % | 52.1 % | 67.5 % | 67.1 % | 50.7 | 76.2 % | 1.15 |
| + ghost filter (20 m) | 78.8 % | 68.1 % | 48.8 % | 65.2 % | 64.9 % | 44.7 | 70.8 % | 0.67 |
| + both | 80.5 % | 69.2 % | 44.1 % | 64.6 % | 65.4 % | 50.0 | 73.2 % | 1.15 |

**Chosen: "fused, labels".** It ties with the baseline on every tracking
number (as it must: positions are unchanged, a built-in check) and adds a
vehicle class from the camera to 62-73 % of reported tracks. Neither
optional step improved mean MOTA, so neither is used.

## Why the two options did not help (negative results)

* **Camera-only detections** helped on run1 (+1.6) and run4 (+1.1) but hurt
  run5 (-4.7; ghosts 0.58 -> 1.67 per frame). On run5 a bus stands next to
  the pole and many YOLOX boxes are cut off by the image border: their
  bottom edge is the border, not the road contact, so flat-ground ranging
  puts them in the wrong place and they become ghost tracks. Recall still
  rose on all three runs (+1.7 to +3.1 points).
* **Ghost filter** removed real cars: on run5 the camera finds only ~55 %
  of close cars (T14b), so "close, in view, not confirmed" is often a real
  car the camera missed (lidar-only detections 4.0 -> 2.6 per frame,
  recall 61.2 -> 53.1 %).

Possible follow-up (not done, would need new test seeds): skip camera-only
boxes that touch the image border.

## Status

Dev result only. Because the chosen row gives the same tracking as the
baseline, no tracking test on fresh seeds is needed for this choice; the
class labels themselves are scored as detections in T14b (test 86.1 %).
Simulation with ideal time sync between camera and lidar.
