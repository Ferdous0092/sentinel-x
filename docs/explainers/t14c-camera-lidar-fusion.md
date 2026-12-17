# T14c: camera-lidar fusion of detections

## Where fusion happens

There are three classic places to combine sensors:

* **Early (raw data)**: e.g. paint lidar points with image colours. Powerful,
  but needs learned models and exact time sync.
* **Late, at the detection level** (this task): each sensor finds objects on
  its own; the lists are matched and merged before the tracker.
* **Track level**: each sensor has its own tracker; the tracks are merged.

Detection-level fusion is simple, explainable and keeps the tracker unchanged.

## The steps (sentinel_x/fusion.py)

1. **Project** each lidar box into each camera (T14a geometry) -> a rectangle
   where the camera should see that object.
2. **Match** these rectangles with the YOLOX boxes: Hungarian method on IoU,
   pairs need IoU >= 0.3.
3. **Merge**:
   * matched (`both`): keep the lidar position (radial error about 0.3 to
     0.5 m, T12) and add the camera class (car / truck / bus) and score;
   * lidar-only: optionally drop it if it is close (< 20 m) and in a camera's
     view, because there YOLOX finds 93-99 % of visible cars (T14b), so an
     unconfirmed close object is probably a lidar ghost;
   * camera-only: optionally add it, placed by **flat-ground ranging**.

## Flat-ground ranging (monocular distance)

A camera measures directions, not distances. If we assume the bottom of the
box touches a flat road at height `ground_z`, the viewing ray through that
pixel hits the road at one point:

    ray = camera position + s * direction,   solve  z(s) = ground_z

Sideways this is precise. In range it is not: a one-pixel error at the box
bottom moves the point by about d^2 / (f * h) metres (d distance, f focal
length in pixels, h camera height), e.g. 30^2 / (480 * 4) = 0.5 m per pixel
at 30 m. So camera-only detections get radial std = 0.5 + d^2 / 800 m in the
tracker (about 1.6 m at 30 m), and are moved 1.5 m outwards, because the box
bottom is the car's near face, not its centre.

## Parked cars

CARLA's parked cars belong to the map and have no ground truth. The lidar
background removes them; for the camera, YOLOX boxes that also appear in the
empty-street image are treated the same way and never become camera-only
detections.

## How the choice is made

Five rows, same detector and tracker, only the input to the tracker changes.
The rule was written in the script before running: highest mean dev MOTA
wins, a simpler row wins if within 0.5 points. The chosen row gives the same
tracks as the baseline, so no tracking test run was needed
(`docs/results/t14c-camera-lidar-fusion.md`).

## Limits

* Flat-ground ranging fails on slopes and for cut-off boxes (bottom edge is
  the image border, not the road contact).
* Fusion uses the same tick for lidar and camera; CARLA makes them perfectly
  synchronous. Real sensors are not: that is where the time-aware parts of
  this project (C1, C5) come back in.
