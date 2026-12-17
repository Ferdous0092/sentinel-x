# ADR-0010: ROS 2 Lyrical in Docker on Ubuntu 26.04

- Status: Accepted (supersedes point 4 of ADR-0006)
- Date: 2026-12-16
- Task: v0.3c

## Context

ADR-0006 planned ROS 2 Jazzy in WSL 2 Ubuntu 24.04. The development laptop
already runs Ubuntu 26.04 in WSL 2, which ROS 2 Lyrical Luth (May 2026)
targets. Installing ROS 2 directly mixes it with the rest of the system and
is hard to reproduce in CI.

## Decision

- ROS 2 Lyrical Luth in the official `ros:lyrical-ros-base` image.
- One `ament_python` package (`ros2/sentinel_x_ros`) whose nodes convert
  messages and call `sentinel_x`; no algorithm code in the nodes.
- CI builds the image and runs the package tests and the whole Python test
  suite inside it.

## Consequences

Anyone with Docker can run the nodes without a ROS 2 install. The image
uses Python 3.14 and Ubuntu's numpy, so the core is also tested there. The
GPU detector is not in the image yet; it needs the NVIDIA container
toolkit.
