FROM ros:humble-ros-base-jammy

ENV DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg PYTHONUNBUFFERED=1
SHELL ["/bin/bash", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions python3-numpy python3-matplotlib python3-pip \
    ros-humble-launch-ros ros-humble-tf2-ros ros-humble-nav-msgs \
    ros-humble-geometry-msgs ros-humble-std-msgs ros-humble-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir 'numpy<2' 'optuna==3.6.1'

WORKDIR /control_ws
COPY src/ src/
RUN source /opt/ros/humble/setup.bash && colcon build --packages-select control_test
COPY docker/control-entrypoint.sh /control-entrypoint.sh
ENTRYPOINT ["/control-entrypoint.sh"]
CMD ["ros2", "launch", "control_test", "control_headless.launch.py"]
