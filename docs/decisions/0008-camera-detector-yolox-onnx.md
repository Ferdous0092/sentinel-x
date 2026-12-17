# ADR-0008: Camera detector: pretrained YOLOX-S through ONNX Runtime

- Status: Accepted
- Date: 2026-12-16
- Task: T14b, v0.3b

## Context

The four pole cameras need a vehicle detector. Options considered: a
torchvision Faster R-CNN (BSD), Ultralytics YOLO (AGPL-3.0, which does not
fit this MIT repository) and YOLOX (Apache-2.0). The detector should run on
CPU and GPU and later in C++ and on a Jetson.

## Decision

- YOLOX-S with the official COCO weights as an ONNX file, run by ONNX
  Runtime. Letterbox, box decoding and NMS are written in NumPy so they
  can be tested without the model.
- On the GPU: the CUDA execution provider, then a TensorRT fp16 engine
  through the same ONNX file (`tensorrt-cu13==10.16.1.11`, the version
  that onnxruntime-gpu 1.32 loads).
- The weights are downloaded, never committed (ADR-0001).

## Consequences

No deep-learning framework in the core. The same file can feed TensorRT in
C++ and on a Jetson. The weights were trained on real photos, not CARLA
images; fine-tuning on CARLA is the next step in `roadmap.md`.
