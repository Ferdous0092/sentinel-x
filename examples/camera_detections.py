"""How well does a pretrained YOLOX find the cars in the CARLA camera images? (T14b)

Run with the PROJECT venv from the repository root (needs the camera and viz
extras and the model file, see the T14b explainer):

    python examples/camera_detections.py data/carla/c4/run1 data/carla/c4/background

Optional: --model models/yolox_s.onnx  --score 0.3  --every 20  --tick 300

For every ``--every``-th tick and every camera, YOLOX runs on the image and
its boxes are compared with the TRUE boxes (T14a projection):

* a true car is "visible" if at least half of its box is not covered by
  a nearer car's box and at least 20 % of that part differs from the
  empty-street image of the same camera; hidden cars still have a true box
  (the truth knows nothing about occlusion), so a detection on a hidden car
  is neither right nor wrong: it is ignored,
* each detection is paired with at most one true box (Hungarian method on
  IoU, the overlap of two rectangles); a pair counts if IoU >= threshold,
* recall = visible cars found / visible cars, by distance from the pole,
* false detections: detections that match no true box. Some are PARKED
  cars: CARLA's parked cars are part of the map, not actors, so they have
  no truth. A false detection that also appears in the empty-street image
  of the same camera is counted as "parked (static)".

The true boxes are the rectangles around projected 3-D boxes, so they are a
bit larger than a tight box around the visible car. Results are therefore
given at IoU 0.5 (the usual threshold) and 0.3 (more forgiving).

This is the DETECTOR alone, with weights trained on real photos (COCO) and
no tuning on CARLA images. Dev runs only (seeds 1, 4, 5).

Saves results/camera_detections.png.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.association import hungarian
from sentinel_x.camera_detection import YoloxDetector, iou
from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import LidarDetectorConfig, estimate_ground_z

BANDS = [(0, 15), (15, 30), (30, 60)]
TEST_SEEDS = {2, 3, 7, 8, 9, 10, 11, 12}

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("run")
p.add_argument("empty")
p.add_argument("--model", default="models/yolox_s.onnx")
p.add_argument("--score", type=float, default=0.3, help="minimum detection score")
p.add_argument("--every", type=int, default=20, help="use every n-th tick (camera: even ticks)")
p.add_argument("--tick", type=int, default=300, help="tick drawn in the picture")
args = p.parse_args()

run, empty = SensorRun(args.run), SensorRun(args.empty)
if run.meta.get("seed") in TEST_SEEDS and run.meta.get("vehicles_spawned", 0) > 0:
    raise SystemExit(f"seed {run.meta['seed']} is a TEST seed: use dev runs (seeds 1, 4, 5)")
empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
ground_z = estimate_ground_z(empty_frames)
r_max = replace(LidarDetectorConfig(), ground_z=ground_z).r_max
detector = YoloxDetector(args.model, score_threshold=args.score)
print(f"model {args.model}, running on {detector.providers[0]}")


def truth_in_image(frame, name, img):
    """[(rect, visible, distance)] for every true car whose box is in this image.

    "Visible" is decided by the CAMERA itself, nearest car first:

    1. pixels of the box already covered by a NEARER car's box are taken
       away (that car hides this one); at least half the box must be left,
    2. at least 20 % of the pixels left must differ from the empty-street
       image of the same camera (otherwise a building or hedge hides it).

    Rule 1 matters when a bus stands right in front of the camera: every
    car behind it has changed pixels in its box, but they are the bus.
    (Lidar points are not used: on run1 the right camera had cars with many
    lidar points but nothing in the image, because lidar rays pass through
    things the camera cannot see through, such as hedges.)
    """
    cam = run.camera(name)
    h, w = img.shape[:2]
    changed = np.abs(img[:, :, :3] - background[name]).max(axis=2) > 0.1
    cars = []
    for box in run.truth(frame.t_s):
        dist = float(np.hypot(box.x, box.y))
        rect = cam.box_rect(box, ground_z)
        if rect is None or dist > r_max:
            continue
        _, depth = cam.project(np.array([[box.x, box.y, ground_z + box.height / 2]]))
        cars.append((float(depth[0]), rect, dist))
    covered = np.zeros((h, w), dtype=bool)
    out = []
    for _, rect, dist in sorted(cars):  # nearest first
        u0, v0, u1, v1 = (int(round(x)) for x in rect)
        sl = (slice(max(v0, 0), v1 + 1), slice(max(u0, 0), u1 + 1))
        own = ~covered[sl]
        free = float(own.mean()) if own.size else 0.0
        seen = float(changed[sl][own].mean()) if own.any() else 0.0
        big_enough = (v1 - v0) >= 8 and (u1 - u0) >= 8
        out.append((rect, big_enough and free >= 0.5 and seen >= 0.2, dist))
        covered[sl] = True
    return out


background = {}
for name in run.camera_names:
    imgs = sorted((empty.folder / name).glob("*.png"))
    if not imgs:
        raise SystemExit(f"{empty.folder}: no images of {name}")
    background[name] = plt.imread(imgs[len(imgs) // 2])[:, :, :3]

# parked cars: what YOLOX finds in the empty street, per camera
static = {}
for name in run.camera_names:
    found = detector.detect(background[name])
    static[name] = np.array([d.rect for d in found]).reshape(-1, 4)

THRESHOLDS = (0.5, 0.3)
stats = {
    t: {"found": np.zeros(len(BANDS)), "cars": np.zeros(len(BANDS)), "false": 0, "parked": 0}
    for t in THRESHOLDS
}
n_images, seconds, n_dets = 0, 0.0, 0
for k in range(0, len(run), args.every):
    frame = run.frame(k)
    if not frame.camera_paths:
        continue
    for name, path in frame.camera_paths.items():
        img = plt.imread(path)
        start = time.perf_counter()
        dets = detector.detect(img)
        seconds += time.perf_counter() - start
        n_images += 1
        n_dets += len(dets)
        truth = truth_in_image(frame, name, img)
        det_rects = np.array([d.rect for d in dets]).reshape(-1, 4)
        true_rects = np.array([t[0] for t in truth]).reshape(-1, 4)
        overlap = iou(det_rects, true_rects)
        for thr in THRESHOLDS:
            s = stats[thr]
            cost = np.where(overlap >= thr, 1.0 - overlap, np.inf)
            pairs = dict(hungarian(cost))  # detection -> true box
            matched_truth = set(pairs.values())
            for j, (_, visible, dist) in enumerate(truth):
                if not visible:
                    continue
                band = next(b for b, (lo, hi) in enumerate(BANDS) if lo <= dist <= hi)
                s["cars"][band] += 1
                s["found"][band] += j in matched_truth
            for i in range(len(dets)):
                if i in pairs:
                    continue  # matched a visible car (found) or a hidden one (ignored)
                if len(static[name]) and iou(det_rects[i : i + 1], static[name]).max() >= 0.5:
                    s["parked"] += 1
                else:
                    s["false"] += 1

print(f"run {run.folder.as_posix()}: {n_images} images ({len(run.camera_names)} cameras)")
print(f"YOLOX: {n_dets / n_images:.1f} vehicle detections per image, "
      f"{1000 * seconds / n_images:.0f} ms per image")  # fmt: skip
for thr in THRESHOLDS:
    s = stats[thr]
    print(f"\nIoU >= {thr}:")
    for b, (lo, hi) in enumerate(BANDS):
        cars = s["cars"][b]
        rec = s["found"][b] / cars if cars else float("nan")
        print(
            f"  recall, visible cars {lo:2d}-{hi:2d} m:  {rec:6.1%}  "
            f"({int(s['found'][b])}/{int(cars)})"
        )
    total = s["cars"].sum()
    print(f"  recall, all visible cars:     {s['found'].sum() / total:6.1%}  ({int(total)} cars)")
    print(f"  false detections per image:   {s['false'] / n_images:6.2f}  "
          f"(+ {s['parked'] / n_images:.2f} parked cars, not in the truth)")  # fmt: skip

# --- picture: all cameras at one tick -----------------------------------------
frame = run.frame(args.tick)
names = run.camera_names
fig, axes = plt.subplots((len(names) + 1) // 2, min(len(names), 2), figsize=(16, 9.5),
                         squeeze=False)  # fmt: skip
for ax, name in zip(axes.flat, names, strict=False):
    img = plt.imread(frame.camera_paths[name])
    ax.imshow(img)
    for rect, visible, _ in truth_in_image(frame, name, img):
        u0, v0, u1, v1 = rect
        ax.add_patch(plt.Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False,
                                   ec="yellow" if visible else "0.6",
                                   ls="-" if visible else "--", lw=1.2))  # fmt: skip
    for d in detector.detect(img):
        ax.add_patch(plt.Rectangle((d.u0, d.v0), d.u1 - d.u0, d.v1 - d.v0, fill=False,
                                   ec="lime", lw=1.5))  # fmt: skip
        ax.text(d.u0, d.v1 + 12, f"{d.label} {d.score:.2f}", color="lime", fontsize=7)
    ax.set(xlim=(0, img.shape[1]), ylim=(img.shape[0], 0))
    ax.set_title(name, fontsize=10)
    ax.axis("off")
fig.suptitle(f"tick {args.tick}: YOLOX (green), true visible (yellow), true hidden (grey)")
fig.tight_layout()
out = Path("results") / "camera_detections.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=100)
print(f"\nsaved {out.as_posix()}")
plt.show()
