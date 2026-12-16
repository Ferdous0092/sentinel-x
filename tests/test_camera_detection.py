"""Tests for the YOLOX pre- and post-processing (T14b). No model needed."""

import numpy as np
import pytest

from sentinel_x.camera_detection import (
    YoloxDetector,
    decode_yolox,
    iou,
    letterbox,
    nms,
    postprocess,
    resize_bilinear,
)

N_640 = 80 * 80 + 40 * 40 + 20 * 20  # 8400 candidates for a 640 input


def test_resize_keeps_a_constant_image_and_a_linear_ramp():
    flat = np.full((10, 20, 3), 7.0)
    np.testing.assert_allclose(resize_bilinear(flat, 5, 8), 7.0)
    ramp = np.tile(np.arange(8.0)[None, :, None], (4, 1, 3))
    out = resize_bilinear(ramp, 4, 16)
    assert out.shape == (4, 16, 3)
    assert np.all(np.diff(out[0, :, 0]) >= 0)  # still increasing left to right


def test_letterbox_scales_pads_and_swaps_to_bgr():
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[..., 0] = 200  # pure red in RGB
    tensor, ratio = letterbox(img, 640)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert ratio == pytest.approx(640 / 960)
    rows = round(540 * ratio)  # 360 image rows, the rest is padding
    assert tensor[0, 2, 0, 0] == pytest.approx(200)  # red is the LAST channel in BGR
    assert tensor[0, 0, 0, 0] == pytest.approx(0)
    assert np.all(tensor[0, :, rows:, :] == 114)  # grey padding below the image


def test_decode_puts_a_box_where_the_cell_is():
    raw = np.zeros((N_640, 85), dtype=np.float32)
    # stride-8 cell (gx=10, gy=5): offset 0.5 -> centre (84, 44); log size 0 -> 8 px
    k = 5 * 80 + 10
    raw[k, :4] = [0.5, 0.5, 0.0, 0.0]
    # first stride-16 cell (gx=0, gy=0): log(2) -> 32 px wide
    raw[80 * 80, :4] = [0.0, 0.0, np.log(2.0), np.log(2.0)]
    dec = decode_yolox(raw)
    np.testing.assert_allclose(dec[k, :4], [80, 40, 88, 48])
    np.testing.assert_allclose(dec[80 * 80, :4], [-16, -16, 16, 16], atol=1e-5)


def test_decode_rejects_a_wrong_size():
    with pytest.raises(ValueError, match="8400"):
        decode_yolox(np.zeros((100, 85)))


def test_iou_and_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    assert iou(boxes[:1], boxes[:1])[0, 0] == pytest.approx(1.0)
    assert iou(boxes[:1], boxes[2:])[0, 0] == 0.0
    assert iou(boxes[:1], boxes[1:2])[0, 0] == pytest.approx(81 / 119)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]  # the duplicate is removed
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.9) == [0, 1, 2]


def _raw_with_car(k, box_offset, cls=2, obj=0.9, prob=0.8):
    raw = np.zeros((N_640, 85), dtype=np.float32)
    raw[k, :4] = box_offset
    raw[k, 4] = obj
    raw[k, 5 + cls] = prob
    return raw


def test_postprocess_keeps_vehicles_and_scales_back():
    k = 5 * 80 + 10  # centre (84, 44) in the 640 input, 8x8 px
    raw = _raw_with_car(k, [0.5, 0.5, 0.0, 0.0])
    (det,) = postprocess(raw, ratio=0.5, image_shape=(1000, 1000))
    assert det.label == "car" and det.score == pytest.approx(0.72)
    np.testing.assert_allclose(det.rect, [160, 80, 176, 96])  # / ratio
    person = _raw_with_car(k, [0.5, 0.5, 0.0, 0.0], cls=0)
    assert postprocess(person, 0.5, (1000, 1000)) == []  # not a vehicle
    weak = _raw_with_car(k, [0.5, 0.5, 0.0, 0.0], obj=0.2)
    assert postprocess(weak, 0.5, (1000, 1000), score_threshold=0.3) == []


def test_postprocess_one_vehicle_one_detection():
    k = 5 * 80 + 10
    raw = _raw_with_car(k, [0.5, 0.5, 0.0, 0.0], cls=2, prob=0.8)
    raw[k + 1, :4] = [-0.4, 0.5, 0.0, 0.0]  # almost the same box ...
    raw[k + 1, 4], raw[k + 1, 5 + 7] = 0.9, 0.6  # ... but called a truck, less sure
    dets = postprocess(raw, 1.0, (640, 640))
    assert [d.label for d in dets] == ["car"]


class _FakeSession:
    def __init__(self, raw):
        self.raw, self.seen = raw, None

    def get_inputs(self):
        class Input:
            name, shape = "images", [1, 3, 640, 640]

        return [Input()]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, feeds):
        self.seen = feeds["images"]
        return [self.raw[None]]


def test_detector_runs_the_whole_chain_with_a_fake_model():
    raw = _raw_with_car(5 * 80 + 10, [0.5, 0.5, 0.0, 0.0])
    session = _FakeSession(raw)
    det = YoloxDetector("unused.onnx", session=session)
    img = np.full((540, 960, 3), 0.5)  # float image 0-1, as matplotlib reads PNGs
    (d,) = det.detect(img)
    assert session.seen.shape == (1, 3, 640, 640)
    assert session.seen[0, 0, 0, 0] == pytest.approx(127.5)  # scaled to 0-255
    np.testing.assert_allclose(d.rect, np.array([80, 40, 88, 48]) / (640 / 960), rtol=1e-5)
    assert det.providers == ["CPUExecutionProvider"]


def test_letterbox_rejects_an_unknown_resizer():
    with pytest.raises(ValueError, match="resize"):
        letterbox(np.zeros((10, 10, 3), dtype=np.uint8), 640, resize="magic")
    with pytest.raises(ValueError, match="resize"):
        YoloxDetector("unused.onnx", session=_FakeSession(np.zeros((N_640, 85))), resize="magic")


def test_opencv_resize_matches_numpy_within_one_grey_level():
    pytest.importorskip("cv2")  # optional extra "camera-fast"; skipped in CI
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (540, 960, 3)).astype(np.uint8)
    a, ratio_a = letterbox(img, 640, resize="numpy")
    b, ratio_b = letterbox(img, 640, resize="opencv")
    assert ratio_a == ratio_b and a.shape == b.shape
    assert np.abs(a - b).max() <= 1.0  # OpenCV rounds uint8 results to whole levels
    assert np.all(b[0, :, 360:, :] == 114)  # same padding
    c, _ = letterbox(np.ascontiguousarray(img[:, :, ::-1]), 640, resize="opencv", bgr=True)
    np.testing.assert_array_equal(b, c)  # a BGR image gives the same tensor


def _postprocess_reference(raw, ratio, image_shape, score_threshold=0.3, nms_iou=0.45):
    """The pre-v0.3 postprocess: decode ALL 8400 candidates, then filter."""
    dec = decode_yolox(raw)
    cls = np.argmax(dec[:, 5:], axis=1)
    score = dec[:, 4] * dec[np.arange(len(dec)), 5 + cls]
    wanted = np.isin(cls, [2, 3, 5, 7]) & (score >= score_threshold)
    boxes, score, cls = dec[wanted, :4] / ratio, score[wanted], cls[wanted]
    h, w = image_shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    return [(tuple(boxes[k]), score[k], int(cls[k])) for k in nms(boxes, score, nms_iou)]


def test_skipping_weak_candidates_before_decoding_changes_nothing():
    rng = np.random.default_rng(1)
    labels = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
    for _ in range(30):
        raw = rng.random((N_640, 85)).astype(np.float32)  # probabilities 0-1, like YOLOX
        raw[:, 2:4] = rng.normal(0.0, 1.0, (N_640, 2))  # log sizes
        raw[:, 4] **= 6  # most candidates have a low objectness, as in real images
        fast = postprocess(raw, 0.7, (540, 960))
        slow = _postprocess_reference(raw, 0.7, (540, 960))
        assert len(fast) == len(slow) > 0
        for d, (rect, score, cls) in zip(fast, slow, strict=True):
            np.testing.assert_allclose(d.rect, rect, rtol=1e-6)
            assert d.score == pytest.approx(score) and labels[d.label] == cls


def test_decode_only_some_rows_is_the_same_as_decoding_all():
    raw = np.random.default_rng(2).normal(0.0, 1.0, (N_640, 85)).astype(np.float32)
    rows = np.array([0, 17, 6400, 8399])
    np.testing.assert_allclose(decode_yolox(raw, rows=rows), decode_yolox(raw)[rows])
