# Explainer: ROS 2 nodes and Docker (v0.3c)

Results: `docs/results/v03c-ros2-docker.md`. Code: `ros2/sentinel_x_ros/`,
`Dockerfile`, CI job `docker`.

## 1. Why ROS 2

Car and robot software is not one program. It is many small programs
(**nodes**) that each do one job and talk through named channels
(**topics**): a lidar driver publishes point clouds, a detector subscribes
to them and publishes objects, a tracker subscribes to those. ROS 2 is the
standard framework for this. Its messages travel over **DDS** (Data
Distribution Service), a publish/subscribe middleware also used in cars.

Benefits: a node can be replaced (a real lidar driver instead of our
replay) without touching the others; nodes can run on different machines;
standard tools work on any topic (`ros2 topic echo`, `ros2 topic hz`, RViz
for 3D views, rosbag for recording).

## 2. Our three nodes

| Node | In | Out | Does |
|---|---|---|---|
| `replay` | a CARLA recording on disk | `/lidar/points` (sensor_msgs/PointCloud2) | plays the lidar at 10 Hz as if it were live |
| `lidar_detector` | `/lidar/points` | `/detections` (geometry_msgs/PoseArray) | T13b: background removal, clustering, car positions |
| `tracker` | `/detections` | `/tracks` (visualization_msgs/MarkerArray) | T13c multi-target tracker; spheres + IDs for RViz |

The nodes contain almost no algorithm code: they convert messages to numpy
(`convert.py`) and call `sentinel_x`. One implementation, two ways to run it.

Standard message types only (no custom .msg files), so no C++ build step is
needed for the package.

## 3. Details that matter

- **Stamps.** Every message carries a header with a time stamp and a frame
  (`rig` = the pole). We stamp the recording time, so the tracker's dt is
  the same as offline.
- **float64.** Point clouds are usually float32. We send float64 so the
  numbers arrive bit for bit, which is what makes the parity check exact.
- **QoS** (quality of service): we use reliable delivery with a queue of
  100 messages, so no frame is lost while a node is busy. A live system
  would often prefer BEST_EFFORT with depth 1 (always the newest frame).
- **Start-up order.** The detector first learns the empty-street
  background (2-3 s). The replay waits until both `/lidar/points` and
  `/detections` have subscribers, so the first frames are not sent into
  the void.
- **Launch file.** `pipeline.launch.py` starts all three nodes with their
  parameters and shuts everything down after the replay is finished.

## 4. Why Docker

ROS 2 Lyrical is built for Ubuntu 26.04 and Python 3.14; installing it by
hand mixes it with everything else on the machine. A **Docker image** packs
an operating system, ROS 2, our package and its dependencies into one file
system; a **container** is a running copy of it. The same image runs on the
laptop, on the CI server and later on other machines, with the same
versions.

Our `Dockerfile` starts from the official `ros:lyrical-ros-base` image,
installs `sentinel_x` into the system Python that ROS 2 uses, builds the
ROS package with **colcon** (the ROS 2 build tool) and makes every command
start with ROS 2 set up. `.dockerignore` keeps the recordings (`data/`,
many GB) out of the image; they are mounted at run time with
`-v "$PWD/data:/data:ro"` (read-only).

CI builds the image on every pull request and runs the package tests and
the whole Python test suite inside it, so the Python 3.14 + Ubuntu numpy
combination is tested too.

## 5. Parity check

`examples/compare_parity.py --other ros` compares the tracks the ROS
tracker wrote with the offline tracker's: same rows, same IDs, differences
around 1e-14 m, same MOTA/IDF1/IDSW on three runs. This proves the ROS
wrapper adds no behaviour of its own; it is the same check that v0.3a did
for C++.

## Words

- **Node / topic / message**: program / named channel / typed data.
- **DDS**: the middleware under ROS 2 that delivers messages.
- **QoS**: delivery rules (reliable or best effort, queue depth).
- **Launch file**: starts several nodes with parameters.
- **colcon**: builds ROS 2 workspaces. **ament_python**: package type for
  Python ROS packages.
- **Image / container**: the packaged file system / a running instance.
