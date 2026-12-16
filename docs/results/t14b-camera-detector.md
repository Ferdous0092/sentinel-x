# T14b: pretrained YOLOX-S on the CARLA cameras (detector alone)

Simulation: CARLA 0.9.16, Town10HD_Opt, one 4 m pole with four 90 deg
cameras (960x540), 30 autopilot cars. Model: official YOLOX-S ONNX
(COCO weights, no training on CARLA), score >= 0.3, NMS IoU 0.45, ONNX
Runtime on the laptop CPU. Every 20th tick, all four cameras (120 images
per run). Script: `examples/camera_detections.py`.

## Scoring rule (frozen before any test run)

* Truth: projected 3-D boxes (T14a), cars within 60 m of the pole.
* Visible, nearest car first: at least half of the box not covered by a
  nearer car's box, and at least 20 % of that free part different from
  the empty-street image of the same camera; box at least 8x8 px.
* Hungarian pairing on IoU; detections on hidden cars are ignored;
  detections also present in the empty-street image are "parked" (CARLA's
  parked cars are map meshes with no truth).

## Dev runs (seeds 1, 4, 5), IoU >= 0.5

| run | 0-15 m | 15-30 m | 30-60 m | all visible | false / image | parked / image |
|---|---|---|---|---|---|---|
| c4/run1 | 99.3 % (134/135) | 87.3 % (69/79) | 82.1 % (87/106) | 90.6 % (320) | 0.47 | 0.25 |
| c4/run4 | 91.2 % (125/137) | 85.9 % (73/85) | 82.6 % (76/92) | 87.3 % (314) | 0.64 | 0.24 |
| c4/run5 | 55.3 % (42/76) | 81.9 % (122/149) | 84.6 % (55/65) | 75.5 % (290) | 0.23 | 0.25 |

Mean recall over the three dev runs: 84.5 % at IoU 0.5 (87.8 % at IoU 0.3).
CPU time 69-76 ms per image.

## How the rule changed on dev data (kept for honesty)

1. Lidar points as "visible" test: dropped, the right camera had cars with
   many lidar points that the camera cannot see (hedge/building corner;
   CARLA lidar sees through objects without collision shapes).
2. Changed pixels only: dropped, on run5 a bus in front of the back camera
   made the cars behind it "visible" (0-15 m recall read 40 %).
3. Nearest-first occlusion + changed pixels: the rule above.

## Reading

* Far cars (30-60 m) are found about 82-85 % of the time.
* The weak spot is CLOSE cars on run5 (55 %): a bus stands next to the
  pole, and cars right beside it are cut off by the image border or
  partly behind it. Truncated, close objects are a known hard case for
  detectors trained on whole objects.
* Not a test result: the rule was set on these runs. Test seeds come next,
  scored once.
