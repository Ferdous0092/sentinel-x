# SENTINEL-X with ROS 2 Lyrical Luth (Ubuntu 26.04), v0.3c.
#
#   docker build -t sentinel-x .
#   docker run --rm sentinel-x                      # runs the tests of the ROS package
#   docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/results:/results" sentinel-x \
#       ros2 launch sentinel_x_ros pipeline.launch.py run:=/data/carla/c4/run1 \
#       background:=/data/carla/c4/background tracks_file:=/results/parity/run1_tracks_ros.txt
#
# CPU only: lidar detector + tracker. The camera detector (YOLOX on the GPU)
# is not in the image yet (needs the NVIDIA container toolkit).
FROM ros:lyrical-ros-base

# numpy comes from Ubuntu (python3-numpy), so pip installs nothing from the internet
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-pip python3-pytest python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# 1. the core Python package (algorithms), into the system Python that ROS 2 uses
WORKDIR /opt/sentinel-x
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps --no-build-isolation --break-system-packages .

# 2. the ROS 2 package (nodes + launch file), built with colcon
WORKDIR /ws
COPY ros2 ./src
RUN . /opt/ros/lyrical/setup.sh && colcon build --event-handlers console_direct-

# every command starts with ROS 2 and our package set up
RUN echo 'source /ws/install/setup.bash' >> /etc/bash.bashrc \
    && sed -i 's|exec "\$@"|source /ws/install/setup.bash\nexec "$@"|' /ros_entrypoint.sh
CMD ["python3", "-m", "pytest", "-q", "/ws/src/sentinel_x_ros/test"]
