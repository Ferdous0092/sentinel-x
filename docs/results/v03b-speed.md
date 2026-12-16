# v0.3b results: the v0.2 pipeline at 10 Hz on a laptop GPU

`examples/time_pipeline.py` times every stage of the v0.2 pipeline (lidar,
radar, YOLOX on 4 cameras, camera-lidar fusion, radar update + tracker) on
recorded CARLA runs, one lidar frame at a time: 5 warm-up frames, then 100
timed frames per run. The sensors run at 10 Hz, so a frame must be finished
in **100 ms**. Dev runs c4/run1, run4, run5 only; nothing is tuned on test
runs.

Machine: laptop, Intel Core Ultra 7 255HX, NVIDIA RTX 5060 Laptop GPU 8 GB
(driver 617.71), Windows, Python 3.12.10, onnxruntime-gpu 1.32.0 (CUDA 13),
TensorRT 10.16.1.11 (pip `tensorrt-cu13`), OpenCV 5.1.0.

## Step by step (run1, mean ms per frame)

| Step | load | YOLOX pre | YOLOX run | YOLOX post | other stages | Total | Processing (no load) | Total p95 |
|---|---|---|---|---|---|---|---|---|
| 0. CPU, numpy (baseline) | 66 | 186 | 120 | 18 | 13 | 402 | 336 | not recorded |
| 1. YOLOX on GPU (CUDA), faster numpy resize | 59 | 76 | 24 | 17 | 11 | 187 | 128 | 194 |
| 2. + OpenCV resize and PNG reading, faster postprocess | 44 | 7.7 | 23.7 | 1.7 | 11 | 88 | 44 | 98 |
| 3. + TensorRT engine, fp16 | 44 | 7.4 | 12.5 | 1.7 | 11 | 77 | 33 | 86 |

"Other stages" = lidar detector + radar detector + fusion + tracker (Python).

What each step did:

1. `onnxruntime-gpu` with the CUDA backend (pip extra `camera-gpu`) runs the
   network 5x faster. The numpy resize was made separable (rows, then
   columns), about 3x faster, same result to 3e-5.
2. OpenCV (pip extra `camera-fast`) reads the PNGs straight into uint8 BGR
   (the order YOLOX wants) and resizes ~15x faster than numpy.
   Post-processing skips candidates whose objectness is already below the
   score threshold before decoding them; the result is exactly the same
   (unit test against the old code).
3. TensorRT builds an engine optimised for this GPU, in half precision
   (fp16); it is cached in `results/trt_cache`, so only the first run waits.

## Do the faster versions find the same cars?

`examples/compare_detectors.py`, run1, 200 camera images spread over the
run, boxes paired by the Hungarian algorithm (IoU >= 0.5):

| Comparison | Boxes (a / b) | Paired | Mean IoU of pairs | Mean / max score difference | Unpaired |
|---|---|---|---|---|---|
| numpy resize vs OpenCV resize (both CUDA) | 688 / 687 | 686 (99.7 %) | 0.998 | 0.002 / 0.020 | 2 / 1, all at score 0.30 |
| CUDA fp32 vs TensorRT fp16 (both OpenCV) | 687 / 686 | 686 (99.9 %) | 0.998 | 0.0008 / 0.007 | 1 / 0, at score 0.30 |

The only differences are boxes sitting exactly on the 0.3 score threshold,
which flip in or out with tiny changes. No measurable accuracy cost.

## Final setup on three runs (TensorRT fp16 + OpenCV)

| Run | load | YOLOX (pre + run + post) | tracker | Total mean | Total p95 | Processing mean | Processing p95 |
|---|---|---|---|---|---|---|---|
| run1 | 44.1 | 21.6 | 6.7 | 76.8 ms | 85.8 ms | 32.8 ms | 39.7 ms |
| run4 | 46.8 | 19.8 | 7.7 | 78.4 ms | 84.2 ms | 31.6 ms | 37.5 ms |
| run5 | 46.8 | 19.8 | 4.2 | 74.2 ms | 81.2 ms | 27.4 ms | 33.1 ms |

All three runs stay under 100 ms at the 95th percentile, with disk loading
included (about 13 frames per second) and without it (about 31-37 frames
per second).

## What this does NOT show

- **Not hard real-time.** Windows and Python give no deadline guarantee;
  p95 means 5 % of frames were slower than that number, and the maximum was
  not checked against the budget. This is "fast enough on average at 10 Hz
  on a laptop GPU", nothing more.
- **Replay, not a car.** "load" (about 45 ms, over half the total) is
  decoding PNG files from disk. A live camera driver hands over decoded
  images, so "processing" is the fairer number, but the live system (driver,
  network, ROS 2 messages) was not measured.
- **One laptop, power mode and temperature not controlled.** Other GPUs,
  battery mode or a hot laptop will give other numbers.
- **Sequential and single-threaded.** The 4 cameras run one after another
  (batch size 1); the stages do not overlap. Batching and pipelining are
  open speed-ups, as is calling the C++ tracker (about 130x faster than the
  Python one, `v03a-cpp-parity.md`), which is not wired in yet.
- 100 frames per run, three dev runs from the same CARLA town.

## Reproduce

```
python -m pip install -e ".[camera-gpu,camera-fast]"
python -m pip install "tensorrt-cu13==10.16.1.11"
python examples/time_pipeline.py data/carla/c4/background data/carla/c4/run1 --provider tensorrt --opencv
python examples/compare_detectors.py data/carla/c4/run1 --a cuda/opencv --b tensorrt/opencv
```

`--provider cpu|cuda|tensorrt` and leaving out `--opencv` give steps 0-2.
onnxruntime-gpu 1.32 needs TensorRT **10** (`nvinfer_10.dll`); pip's
newest `tensorrt-cu13` is 11.x and does not load.
