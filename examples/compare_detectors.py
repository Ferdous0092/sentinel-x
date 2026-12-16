"""Do two camera-detector setups find the same cars? (v0.3 speed work)

Speed changes must not quietly change the results. This runs YOLOX on the
same camera images with two setups and compares the detections. A setup is
BACKEND/RESIZE, for example:

    cuda/numpy        GPU (CUDA), numpy resize: the reference
    cuda/opencv       same, OpenCV resize (rounds to whole grey levels)
    tensorrt/opencv   TensorRT engine in fp16 (half precision), OpenCV resize

Run with the PROJECT venv from the repository root (DEV runs only):

    python examples/compare_detectors.py data/carla/c4/run1 --a cuda/numpy --b cuda/opencv
    python examples/compare_detectors.py data/carla/c4/run1 --a cuda/opencv --b tensorrt/opencv

Optional: --images 200 (camera images, spread over the run).

Detections are paired by the Hungarian algorithm on 1 - IoU; a pair needs
IoU >= 0.5. Printed: how many boxes each setup finds, how many pair up, the
mean IoU and score difference of the pairs, and the unpaired boxes with their
scores (boxes near the 0.3 threshold flip in or out with tiny changes).
"""

import argparse

import cv2
import numpy as np

from sentinel_x.association import hungarian
from sentinel_x.camera_detection import (
    PROVIDERS,
    RESIZERS,
    YoloxDetector,
    iou,
    letterbox,
    postprocess,
)
from sentinel_x.carla_sensors import SensorRun

# test runs (seeds 2, 3, 7-18) are never used for checks like this one
TEST_RUNS = {f"run{seed}" for seed in (2, 3, *range(7, 19))}


def setup(text: str) -> tuple[str, str]:
    backend, _, resize = text.partition("/")
    if backend not in PROVIDERS or resize not in RESIZERS:
        raise argparse.ArgumentTypeError(
            f"{text!r}: use BACKEND/RESIZE with BACKEND in {sorted(PROVIDERS)}, "
            f"RESIZE in {list(RESIZERS)}"
        )
    return backend, resize


p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("run")
p.add_argument("--a", type=setup, default=("cuda", "numpy"))
p.add_argument("--b", type=setup, default=("cuda", "opencv"))
p.add_argument("--model", default="models/yolox_s.onnx")
p.add_argument("--images", type=int, default=200)
args = p.parse_args()

run = SensorRun(args.run)
if run.folder.name in TEST_RUNS:
    raise SystemExit(f"{run.folder.name}: use a DEV run (run1, run4, run5) for this check")
detectors = {}
for name, (backend, resize) in [("a", args.a), ("b", args.b)]:
    detectors[name] = YoloxDetector(args.model, providers=PROVIDERS[backend], resize=resize)
    if backend != "cpu" and detectors[name].providers[0] == "CPUExecutionProvider":
        raise SystemExit(f"setup {name}: {backend} did not load (fell back to CPU), stopping")
labels = {n: f"{d.providers[0].replace('ExecutionProvider', '')}/{d.resize}"
          for n, d in detectors.items()}  # fmt: skip

paths = [run.folder / cam / f"{f.stem}.png" for f in run.frame_paths for cam in run.camera_names]
paths = [path for path in paths if path.is_file()]
paths = [paths[i] for i in np.linspace(0, len(paths) - 1, min(args.images, len(paths))).astype(int)]

count = {"a": 0, "b": 0}
ious, score_diffs, unpaired = [], [], {"a": [], "b": []}
for path in paths:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # uint8 BGR
    dets = {}
    for name, yolox in detectors.items():
        tensor, ratio = letterbox(img, yolox.size, yolox.resize, bgr=True)
        raw = yolox.session.run(None, {yolox.input_name: tensor})[0][0]
        dets[name] = postprocess(raw, ratio, img.shape[:2], yolox.score_threshold,
                                 yolox.nms_iou, size=yolox.size)  # fmt: skip
    a, b = dets["a"], dets["b"]
    count["a"], count["b"] = count["a"] + len(a), count["b"] + len(b)
    pairs = []
    if a and b:
        overlap = iou(np.array([d.rect for d in a]), np.array([d.rect for d in b]))
        pairs = [(i, j) for i, j in hungarian(1.0 - overlap) if overlap[i, j] >= 0.5]
        ious += [overlap[i, j] for i, j in pairs]
        score_diffs += [abs(a[i].score - b[j].score) for i, j in pairs]
    unpaired["a"] += [a[i].score for i in set(range(len(a))) - {i for i, _ in pairs}]
    unpaired["b"] += [b[j].score for j in set(range(len(b))) - {j for _, j in pairs}]

print(f"{run.folder.as_posix()}: {len(paths)} camera images")
print(f"  setup a: {labels['a']}   setup b: {labels['b']}")
print(f"  detections      a {count['a']}   b {count['b']}")
print(f"  paired          {len(ious)} ({len(ious) / max(count['a'], 1):.1%} of a)")
if ious:
    print(f"  pair IoU        mean {np.mean(ious):.4f}   min {np.min(ious):.4f}")
    print(f"  |score diff|    mean {np.mean(score_diffs):.4f}   max {np.max(score_diffs):.4f}")
for name in ("a", "b"):
    scores = unpaired[name]
    detail = f"   scores {min(scores):.2f}-{max(scores):.2f}" if scores else ""
    print(f"  only in {name}       {len(scores)}{detail}")
