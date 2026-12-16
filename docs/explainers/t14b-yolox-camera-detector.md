# T14b: a pretrained camera detector (YOLOX in ONNX Runtime)

## What the pieces are

* **YOLOX-S** (Megvii, 2021, Apache-2.0): a one-stage object detector.
  "One-stage" means one pass of the network gives the boxes directly (no
  separate "propose regions, then classify" step like Faster R-CNN). It
  was trained on COCO (real photos, 80 classes; we keep car, truck, bus,
  motorcycle).
* **ONNX**: a file format for trained networks that does not depend on
  the training framework (PyTorch). **ONNX Runtime** runs such a file on
  CPU or GPU. The same file can later become a **TensorRT** engine and be
  loaded from **C++**: that is why we chose this path.

## What happens to one image (sentinel_x/camera_detection.py)

1. **Letterbox**: the 960x540 image is scaled by 640/960 to 640x360 and
   placed in the top-left of a 640x640 grey (114) square. Scaling the
   same in both directions keeps cars from looking squashed. The channel
   order is swapped to BGR because YOLOX was trained on OpenCV images.
2. **Network**: 8400 candidate boxes = one per cell of three grids:
   80x80 (8 px cells, small objects), 40x40 (16 px), 20x20 (32 px, large
   objects). Each candidate has 85 numbers: 4 for the box, 1
   "objectness" (is there any object?), 80 class probabilities.
3. **Decode**: centre = (cell position + predicted offset) x cell size;
   width = exp(predicted value) x cell size. The exp keeps sizes positive.
4. **Score** = objectness x class probability; drop non-vehicles and
   scores below 0.3.
5. **Non-maximum suppression (NMS)**: neighbouring cells all see the same
   car, so there are many overlapping boxes. Keep the best one, delete
   every box overlapping it by IoU > 0.45, repeat. We do this across
   classes, so a car that the network half-thinks is a truck still gives
   ONE detection.
6. **Scale back** by 1 / 0.667 to original pixels.

**IoU** (intersection over union) = overlap area / combined area of two
rectangles: 1 = identical, 0 = no overlap.

## How it is scored (examples/camera_detections.py)

* Truth = projected 3-D boxes from T14a. "Visible", nearest car first: at
  least half of the box is not already covered by a nearer car's box, and
  at least 20 % of that free part differs from the empty-street image of
  the same camera. Detections on hidden cars are ignored. (First version
  had only the pixel rule; on dev run5 a bus in front of the back camera
  made every car behind it "visible", so recall at 0-15 m read 40 %. The
  nearest-first rule fixes that.) (Lidar points are not used for
  this: on run1 the right camera had 48 cars with plenty of lidar points
  but unchanged pixels. Lidar rays in CARLA hit collision shapes, and
  things like hedges may have none, so the lidar can "see" cars the
  camera cannot.)
* Pairing: Hungarian method on IoU, so one detection cannot count for two
  cars. Reported at IoU 0.5 (standard) and 0.3, because our true boxes
  are a bit loose.
* Parked cars in CARLA are part of the map and have no truth. A
  "false" detection that also appears in the empty-street image is
  reported separately as a parked car, not as an error.

## Limits (say these in an interview)

* COCO weights on synthetic images: a domain gap. Fine-tuning on CARLA
  images (we can make labels automatically from the projected boxes) is
  the obvious next improvement.
* Far cars are only a few pixels tall; any detector struggles there.
* Speed numbers from Python on a laptop are only indicative.
