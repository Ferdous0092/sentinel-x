"""Find cars in camera images with a pretrained YOLOX model (T14b).

The model is the official YOLOX ONNX export (Megvii, Apache-2.0), trained on
COCO real photos. It runs in ONNX Runtime; the same .onnx file can later be
turned into a TensorRT engine and loaded from C++ (roadmap v0.3).

Everything around the network is written here, in numpy, so it can be
tested without the model and explained line by line:

1. ``letterbox``: scale the image to fit 640x640 without distortion, pad
   the rest with grey (114), reorder to the channel layout YOLOX expects.
2. the network (ONNX Runtime): 8400 candidate boxes, each with 85 numbers.
3. ``decode_yolox``: turn the raw numbers into pixel boxes. YOLOX predicts
   on three grids (strides 8, 16, 32 px); each cell predicts an offset of
   the box centre from the cell and log width/height.
4. score = objectness x class probability; keep vehicle classes only.
5. ``nms``: non-maximum suppression removes overlapping duplicates (across
   classes: one vehicle, one detection).
6. scale back to the original image.

The core of the project stays numpy-only: ``onnxruntime`` is imported only
when a ``YoloxDetector`` is created (optional extra ``camera``). OpenCV is
optional too (extra ``camera-fast``): ``letterbox(..., resize="opencv")``
uses its resize, which is what the official YOLOX demo uses and is about
50x faster than the numpy one (v0.3 speed work).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

try:  # optional, only for resize="opencv" (pip extra "camera-fast")
    import cv2
except ImportError:  # pragma: no cover - depends on what is installed
    cv2 = None

RESIZERS = ("numpy", "opencv")

# ONNX Runtime backends by short name (v0.3 speed work). Each falls back to the
# next one in its list if it cannot load. TensorRT builds an optimised "engine"
# for this GPU the first time (can take minutes) and keeps it in
# results/trt_cache, so later runs start fast; fp16 = half-precision maths.
PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt": [
        (
            "TensorrtExecutionProvider",
            {
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": "results/trt_cache",
            },
        ),
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
}


def _add_tensorrt_libs_to_path() -> None:
    """Let Windows find nvinfer_10.dll from the pip package ``tensorrt-cu13`` (if installed).

    ONNX Runtime's ``preload_dlls`` covers CUDA and cuDNN but not TensorRT, so
    without this the PATH would have to be set by hand in every new window.
    """
    import importlib.util
    import os

    spec = importlib.util.find_spec("tensorrt_libs")
    if spec is not None and spec.submodule_search_locations:
        folder = list(spec.submodule_search_locations)[0]
        if folder not in os.environ.get("PATH", ""):
            os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


# COCO class index -> name, only the road vehicles we care about
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
YOLOX_S_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"


@dataclass(frozen=True)
class CameraDetection:
    """One detected vehicle in one image (pixels, u right, v down)."""

    u0: float
    v0: float
    u1: float
    v1: float
    score: float
    label: str

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (self.u0, self.v0, self.u1, self.v1)


def resize_bilinear(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Resize an (H, W, C) image with bilinear interpolation (numpy only), float32.

    Separable: first blend between the two nearest ROWS, then between the
    two nearest COLUMNS. Mathematically the same as blending the four
    neighbours at once, but it touches far less memory (v0.3 speed work:
    about 3x faster; results differ only by float32 rounding, ~3e-5).
    """
    h, w = img.shape[:2]
    src = np.asarray(img, dtype=np.float32)
    # pixel centres of the new image, mapped into the old one
    y = (np.arange(new_h) + 0.5) * h / new_h - 0.5
    x = (np.arange(new_w) + 0.5) * w / new_w - 0.5
    y0 = np.clip(np.floor(y).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 1)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy = np.clip(y - y0, 0.0, 1.0).astype(np.float32)[:, None, None]
    wx = np.clip(x - x0, 0.0, 1.0).astype(np.float32)[None, :, None]
    rows = src[y0] * (1 - wy) + src[y1] * wy  # (new_h, W, C)
    return rows[:, x0] * (1 - wx) + rows[:, x1] * wx  # (new_h, new_w, C)


def letterbox(
    img_rgb: np.ndarray, size: int = 640, resize: str = "numpy", bgr: bool = False
) -> tuple[np.ndarray, float]:
    """Image (H, W, 3) RGB, values 0-255 -> network input (1, 3, size, size) and scale.

    The image is scaled by ``ratio = min(size / H, size / W)`` so it fits
    without distortion, placed in the TOP-LEFT corner (as YOLOX was trained)
    and the rest is filled with 114. YOLOX was trained on OpenCV images, so
    the channels are reordered RGB -> BGR. No mean/std normalisation: the
    official 0.1.1 ONNX models take raw 0-255 values.

    ``resize``: "numpy" (default, ``resize_bilinear``) or "opencv"
    (``cv2.resize`` INTER_LINEAR, same maths; on uint8 images OpenCV rounds
    the result to whole grey levels, exactly like the official YOLOX demo).
    ``bgr=True``: the image is already BGR (as ``cv2.imread`` returns it), so
    no reordering is needed; this saves a copy of the full image.
    """
    if resize not in RESIZERS:
        raise ValueError(f"resize must be one of {RESIZERS}, got {resize!r}")
    h, w = img_rgb.shape[:2]
    ratio = min(size / h, size / w)
    new_h, new_w = int(round(h * ratio)), int(round(w * ratio))
    tensor = np.full((1, 3, size, size), 114.0, dtype=np.float32)
    if resize == "opencv":
        if cv2 is None:
            raise ImportError('resize="opencv" needs OpenCV: pip install -e ".[camera-fast]"')
        img = np.ascontiguousarray(img_rgb[:, :, :3])
        if img.dtype != np.uint8:
            img = img.astype(np.float32)
        small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        small = resize_bilinear(img_rgb[:, :, :3], new_h, new_w)
    if not bgr:
        small = small[:, :, ::-1]  # RGB -> BGR (a view, no copy)
    tensor[0, :, :new_h, :new_w] = small.transpose(2, 0, 1)  # HWC -> CHW
    return tensor, ratio


@lru_cache(maxsize=8)
def _grid(size: int, strides: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Cell positions (N, 2) and strides (N, 1) of all candidates. Built once, then cached."""
    grids, cell_strides = [], []
    for s in strides:
        n = size // s
        gy, gx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([gx, gy], axis=-1).reshape(-1, 2))
        cell_strides.append(np.full((n * n, 1), s))
    grid = np.concatenate(grids).astype(np.float32)
    stride = np.concatenate(cell_strides).astype(np.float32)
    grid.flags.writeable = stride.flags.writeable = False  # shared by every call
    return grid, stride


def decode_yolox(
    raw: np.ndarray, size: int = 640, strides=(8, 16, 32), rows: np.ndarray | None = None
) -> np.ndarray:
    """Raw output (N, 5 + classes) -> (N, 5 + classes) with boxes as x0, y0, x1, y1.

    For a cell at grid position (gx, gy) with stride s:
    centre = (offset + grid) * s, width/height = exp(log size) * s.
    ``rows``: decode only these candidates (indices into ``raw``).
    """
    grid, stride = _grid(size, tuple(strides))
    if raw.shape[0] != grid.shape[0]:
        raise ValueError(f"expected {grid.shape[0]} candidates for size {size}, got {raw.shape[0]}")
    if rows is not None:
        raw, grid, stride = raw[rows], grid[rows], stride[rows]
    out = raw.astype(np.float32)  # astype makes a copy, raw is not changed
    centre = (out[:, :2] + grid) * stride
    half = np.exp(out[:, 2:4]) * stride / 2
    out[:, 0:2] = centre - half
    out[:, 2:4] = centre + half
    return out


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of boxes a (N, 4) and b (M, 4) -> (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Non-maximum suppression: indices of the boxes kept, best first.

    Take the best-scoring box, drop every other box that overlaps it by more
    than ``iou_threshold``, repeat with what is left.
    """
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    keep: list[int] = []
    while order:
        best = order.pop(0)
        keep.append(int(best))
        if not order:
            break
        overlap = iou(boxes[[best]], boxes[order])[0]
        order = [i for i, o in zip(order, overlap, strict=True) if o <= iou_threshold]
    return keep


def postprocess(
    raw: np.ndarray,
    ratio: float,
    image_shape: tuple[int, int],
    score_threshold: float = 0.3,
    nms_iou: float = 0.45,
    classes: dict[int, str] | None = None,
    size: int = 640,
) -> list[CameraDetection]:
    """Raw network output (N, 85) -> vehicle detections in original image pixels."""
    classes = VEHICLE_CLASSES if classes is None else classes
    # score = objectness x class probability, both between 0 and 1, so the
    # score is never above the objectness: a candidate whose objectness is
    # already below the threshold can never pass. Skip those BEFORE decoding
    # (usually all but a few dozen of the 8400; same result, v0.3 speed work).
    raw = np.asarray(raw)
    dec = decode_yolox(raw, size, rows=np.flatnonzero(raw[:, 4] >= score_threshold))
    cls = np.argmax(dec[:, 5:], axis=1)
    score = dec[:, 4] * dec[np.arange(len(dec)), 5 + cls]
    wanted = np.isin(cls, list(classes)) & (score >= score_threshold)
    boxes, score, cls = dec[wanted, :4] / ratio, score[wanted], cls[wanted]
    h, w = image_shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    # class-agnostic NMS: one vehicle should give ONE detection, even if the
    # network is unsure whether it is a car or a truck (it keeps the best label)
    return [
        CameraDetection(*map(float, boxes[k]), float(score[k]), classes[int(cls[k])])
        for k in nms(boxes, score, nms_iou)
    ]


class YoloxDetector:
    """YOLOX in ONNX Runtime. ``providers`` default: CUDA if available, else CPU."""

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.3,
        nms_iou: float = 0.45,
        providers: list[str] | None = None,
        session=None,
        resize: str = "numpy",
    ) -> None:
        if resize not in RESIZERS:
            raise ValueError(f"resize must be one of {RESIZERS}, got {resize!r}")
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        self.resize = resize
        if session is None:  # tests pass a fake session instead
            import onnxruntime as ort  # optional dependency, see pyproject "camera"

            wanted = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            # a provider is a name or (name, options), as ONNX Runtime accepts both
            names = [p[0] if isinstance(p, tuple) else p for p in wanted]
            if "TensorrtExecutionProvider" in names:
                _add_tensorrt_libs_to_path()
            if "CPUExecutionProvider" not in names[:1] and hasattr(ort, "preload_dlls"):
                try:  # onnxruntime-gpu: load the CUDA/cuDNN DLLs installed by pip (Windows)
                    ort.preload_dlls()
                except Exception:  # noqa: BLE001 - CPU build or no pip CUDA: fall back quietly
                    pass
            available = ort.get_available_providers()
            session = ort.InferenceSession(
                str(model_path),
                providers=[p for p, n in zip(wanted, names, strict=True) if n in available],
            )
        self.session = session
        inp = session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])

    @property
    def providers(self) -> list[str]:
        return list(self.session.get_providers())

    def detect(self, img_rgb: np.ndarray) -> list[CameraDetection]:
        """Image (H, W, 3) RGB, uint8 0-255 or float 0-1 -> vehicle detections."""
        img = np.asarray(img_rgb)[:, :, :3]
        if img.dtype != np.uint8 and img.max() <= 1.0:
            img = img * 255.0
        tensor, ratio = letterbox(img, self.size, self.resize)
        raw = self.session.run(None, {self.input_name: tensor})[0][0]
        return postprocess(
            raw, ratio, img.shape[:2], self.score_threshold, self.nms_iou, size=self.size
        )
