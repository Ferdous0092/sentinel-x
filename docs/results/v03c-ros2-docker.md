# v0.3c results: the lidar pipeline as ROS 2 nodes in Docker

Three ROS 2 nodes (package `ros2/sentinel_x_ros`, ROS 2 Lyrical Luth in the
official `ros:lyrical-ros-base` image, Ubuntu 26.04, Python 3.14) run the
lidar part of the pipeline on recorded CARLA runs:

```
replay  --/lidar/points-->  lidar_detector  --/detections-->  tracker  --/tracks-->  (RViz)
        PointCloud2, 10 Hz                  PoseArray                  MarkerArray
```

The nodes call the same `sentinel_x` functions as the offline examples
(T13b detector, T13c tracker). The question: does putting them behind ROS 2
topics change anything? Dev runs c4/run1, run4, run5; nothing is tuned.

Machine: the same laptop as v0.3b (Intel Core Ultra 7 255HX), Docker Engine
in WSL 2 (Ubuntu 26.04), CPU only.

## Same tracks as the offline pipeline

The tracker node writes every reported track to a text file;
`examples/compare_parity.py --other ros` compares it with the offline Python
tracker on the same run (`examples/export_detections.py`).

| Run | Track rows (offline / ROS 2) | Same IDs in every row | Max position diff | MOTA (offline / ROS 2) | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| run1 | 3501 / 3501 | yes | 1.4e-14 m | 79.4 / 79.4 % | 72.4 / 72.4 % | 41 / 41 |
| run4 | 3556 / 3556 | yes | 1.4e-14 m | 68.3 / 68.3 % | 69.4 / 69.4 % | 43 / 43 |
| run5 | 3332 / 3332 | yes | 7.1e-15 m | 56.8 / 56.8 % | 58.1 / 58.1 % | 52 / 52 |

No frame was lost (300 of 300 on every run) and every metric is identical.
Points and positions travel as float64, so the only differences are
rounding in the time stamps (ROS time is whole nanoseconds).

## Time per frame inside the nodes

Callback time = from receiving a message to publishing the result, measured
in the node (ms per frame, 300 frames, replay in real time at 10 Hz):

| Run | lidar_detector mean / p95 / max | tracker mean / p95 / max |
|---|---|---|
| run1 | 1.44 / 2.07 / 2.41 | 2.43 / 5.53 / 6.70 |
| run4 | 1.48 / 2.08 / 2.77 | 2.65 / 5.89 / 7.52 |
| run5 | 1.51 / 1.95 / 2.43 | 2.19 / 4.31 / 5.59 |

Both nodes use well under 10 % of the 100 ms frame budget.

## What this does NOT show

- **Lidar only.** The camera detector (YOLOX, GPU) and the radar update are
  not ROS nodes yet; YOLOX in Docker needs the NVIDIA container toolkit.
- **Callback time, not end-to-end latency.** Time spent in DDS (the ROS 2
  message transport) between nodes was not measured; message stamps carry
  the recording time, not the wall-clock send time.
- **Reliable QoS with a deep queue** (100 messages): a slow node would fall
  behind instead of dropping frames. Good for a parity check; a live system
  would rather drop old frames.
- **Replay from disk in WSL 2**, one laptop, three dev runs.

## Reproduce

In Ubuntu (WSL 2) with Docker, from the repository root:

```
docker build -t sentinel-x .
docker run --rm sentinel-x
docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/results:/results" sentinel-x \
    ros2 launch sentinel_x_ros pipeline.launch.py run:=/data/carla/c4/run1 \
    background:=/data/carla/c4/background tracks_file:=/results/parity/run1_tracks_ros.txt
```

then, in the project venv:

```
python examples/export_detections.py data/carla/c4/background data/carla/c4/run1
python examples/compare_parity.py data/carla/c4/run1 --other ros
```
