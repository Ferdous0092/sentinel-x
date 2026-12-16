# T14a: from a 3-D point to a pixel (the pinhole camera)

## Why this comes before any detector

A camera detector gives rectangles in PIXELS. The tracker works in METRES
in the rig frame. To compare the two (score the detector against the
truth, or match a camera detection with a lidar detection) we must be
able to move between them. If that step is wrong, every later number is
wrong, and no detector can fix it.

## The three steps

1. **Rig frame -> world**: undo what `to_rig` does (flip y back, add the
   pole's position). `from_rig` is its exact inverse; a test checks that
   going there and back gives the same points.
2. **World -> camera frame**: the recorder saved the camera's 4x4
   sensor-to-world matrix M = [R | t]. The inverse is R^T (x - t), because
   a rotation matrix is orthonormal. In CARLA's camera frame x points
   forward (depth), y right, z up.
3. **Camera frame -> pixel** (pinhole model): a point at depth x appears
   smaller the further away it is, so divide by x:

       u = cx + f * y / x        v = cy - f * z / x

   f is the focal length in pixels and (cx, cy) the image centre. The
   minus sign is there because image rows count DOWNWARDS. With a 90 deg
   field of view and 960 px width, f = 960 / (2 tan 45 deg) = 480 px.
   These numbers are the matrix K saved in meta.json.

## From a 3-D box to a 2-D rectangle

`TruthBox.corners_3d` gives the 8 corners of a car's box (standing on the
road at `ground_z`, as high as CARLA's bounding box). Project all 8; the
smallest rectangle around them is what a detector should find. If any
corner is behind the camera the box is skipped; if part of it is outside
the image the rectangle is clipped to the border.

## How we check it (examples/view_camera_projection.py)

* Picture: yellow rectangles must sit on the cars in the image.
* Number: an image of the EMPTY street from the same camera is compared
  pixel by pixel. Changed pixels are cars (and shadows). Inside a correct
  rectangle most pixels changed; in a same-size rectangle beside it few
  did.

A tempting check that proves nothing: "lidar points on the car fall
inside its rectangle". A point inside a 3-D box always projects inside
that box's rectangle, even with a completely wrong camera matrix, because
both use the same (wrong) projection.

## Limits

* The truth knows nothing about occlusion: hidden cars still get a
  rectangle. Later scoring must use only cars that are actually visible.
* No lens distortion: CARLA's camera is an ideal pinhole. A real camera
  needs a calibration step (e.g. a checkerboard) first.

## Why four cameras

The first check on run1 showed the geometry is right, but the single
camera looked down one street: about 1 visible car per image, mostly
10-20 px small and far away, while the lidar sees about 13 cars all
around. A detector cannot do much with that, and camera-lidar matching
needs both sensors to see the same cars. Four 90 deg cameras turned by
0, 90, 180 and 270 deg cover 360 deg, like the lidar. Real roadside units
and cars use several cameras for the same reason.
