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
when a ``YoloxDetector`` is created (optional extra ``camera``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
    """Resize an (H, W, C) image with bilinear interpolation (numpy only)."""
    h, w = img.shape[:2]
    src = img.astype(np.float32)
    # pixel centres of the new image, mapped into the old one
    y = (np.arange(new_h) + 0.5) * h / new_h - 0.5
    x = (np.arange(new_w) + 0.5) * w / new_w - 0.5
    y0 = np.clip(np.floor(y).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 1)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy = np.clip(y - y0, 0.0, 1.0)[:, None, None]
    wx = np.clip(x - x0, 0.0, 1.0)[None, :, None]
    top = src[y0][:, x0] * (1 - wx) + src[y0][:, x1] * wx
    bottom = src[y1][:, x0] * (1 - wx) + src[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


def letterbox(img_rgb: np.ndarray, size: int = 640) -> tuple[np.ndarray, float]:
    """Image (H, W, 3) RGB, values 0-255 -> network input (1, 3, size, size) and scale.

    The image is scaled by ``ratio = min(size / H, size / W)`` so it fits
    without distortion, placed in the TOP-LEFT corner (as YOLOX was trained)
    and the rest is filled with 114. YOLOX was trained on OpenCV images, so
    the channels are reordered RGB -> BGR. No mean/std normalisation: the
    official 0.1.1 ONNX models take raw 0-255 values.
    """
    h, w = img_rgb.shape[:2]
    ratio = min(size / h, size / w)
    new_h, new_w = int(round(h * ratio)), int(round(w * ratio))
    canvas = np.full((size, size, 3), 114.0, dtype=np.float32)
    canvas[:new_h, :new_w] = resize_bilinear(img_rgb[:, :, :3], new_h, new_w)
    bgr = canvas[:, :, ::-1]
    return np.ascontiguousarray(bgr.transpose(2, 0, 1)[None], dtype=np.float32), ratio


def decode_yolox(raw: np.ndarray, size: int = 640, strides=(8, 16, 32)) -> np.ndarray:
    """Raw output (N, 5 + classes) -> (N, 5 + classes) with boxes as x0, y0, x1, y1.

    For a cell at grid position (gx, gy) with stride s:
    centre = (offset + grid) * s, width/height = exp(log size) * s.
    """
    grids, cell_strides = [], []
    for s in strides:
        n = size // s
        gy, gx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([gx, gy], axis=-1).reshape(-1, 2))
        cell_strides.append(np.full((n * n, 1), s))
    grid = np.concatenate(grids).astype(np.float32)
    stride = np.concatenate(cell_strides).astype(np.float32)
    if raw.shape[0] != grid.shape[0]:
        raise ValueError(f"expected {grid.shape[0]} candidates for size {size}, got {raw.shape[0]}")
    out = raw.astype(np.float32).copy()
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
    dec = decode_yolox(raw, size)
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
    ) -> None:
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        if session is None:  # tests pass a fake session instead
            import onnxruntime as ort  # optional dependency, see pyproject "camera"

            available = ort.get_available_providers()
            wanted = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
            session = ort.InferenceSession(
                str(model_path), providers=[p for p in wanted if p in available]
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
        tensor, ratio = letterbox(img, self.size)
        raw = self.session.run(None, {self.input_name: tensor})[0][0]
        return postprocess(
            raw, ratio, img.shape[:2], self.score_threshold, self.nms_iou, size=self.size
        )
