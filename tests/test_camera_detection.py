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
