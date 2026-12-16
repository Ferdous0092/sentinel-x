# Explainer: making the pipeline real-time (v0.3b)

Results: `docs/results/v03b-speed.md`. This page explains the ideas so you
can defend them.

## 1. Measure first

Before changing anything, `examples/time_pipeline.py` timed each stage with
`time.perf_counter()` (a high-resolution clock). The first result: 402 ms
per frame, and 76 % of it was YOLOX **pre-processing and the network**,
not the tracker. Without measuring, the natural guess ("the tracker is
slow, port it to C++") would have saved 8 ms out of 402.

Why mean, median AND p95: the mean can hide a few very slow frames. The
95th percentile (p95) is the time that 95 % of frames beat; a real-time
check uses it, not the mean. Five warm-up frames are not timed, because
the first GPU calls include one-off setup (memory allocation, engine
loading).

## 2. GPU with ONNX Runtime "execution providers"

ONNX Runtime runs the same `.onnx` model on different backends, called
execution providers: CPU, CUDA (NVIDIA GPU) and TensorRT. You pass a list
in order of preference; if one cannot load, it falls back to the next one
and prints an error. That is why the script prints which provider actually
ran: "asked: cuda" is not proof that CUDA ran.

The GPU package needs NVIDIA's CUDA and cuDNN libraries (DLLs on Windows).
The pip package installs them, and `ort.preload_dlls()` tells Windows where
they are. Error 126 "module could not be found" on Windows almost always
means a DLL is not on the search path or has the wrong version.

## 3. Pre-processing: resize with OpenCV

The 960x540 camera image must become a 640x640 input (scaled to 640x360,
padded with grey). Bilinear resize blends the four nearest pixels. The
numpy version builds big temporary arrays; OpenCV does the same maths in
optimised C++ with SIMD (one instruction on several pixels at once), about
15x faster. OpenCV rounds to whole grey levels on 8-bit images (at most 1
level difference), which is exactly what the official YOLOX demo does.

OpenCV also reads PNGs in BGR order, the order YOLOX was trained with, so
the channel swap and an extra copy of the full image disappear.

## 4. Post-processing: skip what can never pass

YOLOX outputs 8400 candidate boxes. score = objectness x class probability,
and both are between 0 and 1, so the score can never be higher than the
objectness. A candidate with objectness below the threshold (0.3) can
therefore be dropped BEFORE decoding. Usually only a few dozen of the 8400
are left. The answer is mathematically the same, and a unit test checks it
against the old code on random inputs.

## 5. TensorRT and fp16

TensorRT is NVIDIA's inference optimiser. It takes the network and builds
an "engine" for this exact GPU: it fuses layers (for example convolution +
activation in one step), picks the fastest kernel for each layer by trying
them, and can use **fp16** (16-bit floating point, half precision) instead
of fp32. fp16 halves memory traffic and uses the GPU's tensor cores, so
the network ran 23.5 -> 12.5 ms. Building the engine takes minutes, so it
is cached on disk (`results/trt_cache`).

Version trap: onnxruntime-gpu 1.32 was built against TensorRT 10 and looks
for `nvinfer_10.dll`. pip's newest TensorRT is 11, which ships different
DLL names, so it silently fell back to CUDA until TensorRT 10.16 was pinned.

## 6. Did the speed-ups change the answer?

Faster is worthless if the detector now sees different cars. fp16 has about
3 decimal digits of precision, and the OpenCV resize rounds, so the outputs
change slightly. `examples/compare_detectors.py` runs both setups on the
same 200 images and pairs the boxes with the Hungarian algorithm. 686 of
687 boxes pair up with IoU 0.998; the only differences are boxes exactly at
the 0.3 threshold. This check is what makes the speed claim honest.

## 7. What "real-time" means here (interview answer)

"The pipeline processes 10 Hz recorded sensor data in 77 ms per frame on
average, p95 under 86 ms, on a laptop RTX 5060, about 31 ms without disk
decoding." It is NOT hard real-time: Windows and Python give no guarantee
that every frame meets a deadline, and the live sensor path was not
measured. Hard real-time needs a real-time OS, bounded worst-case times and
no garbage-collected language in the loop, which is what the C++ / ROS 2 /
Jetson steps are for.

## Words

- **Latency**: time for one frame through the pipeline. **Throughput**:
  frames per second. Here they are simply 1 / latency, because the stages
  run one after another.
- **p95**: 95th percentile, 95 % of frames are faster.
- **Execution provider**: ONNX Runtime backend (CPU, CUDA, TensorRT).
- **fp32 / fp16**: 32-bit / 16-bit floating-point numbers.
- **Engine**: a TensorRT network compiled for one GPU model.
