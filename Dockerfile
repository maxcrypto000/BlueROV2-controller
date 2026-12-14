# ==============================================================================
# Dockerfile for BlueROV2 Navigation & Evolution Strategy (sviluppo2)
# ROS 2 Humble + Ignition Gazebo Fortress + BlueROV2 + Thruster Manager
# ==============================================================================

FROM osrf/ros:humble-desktop

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV ROS_DISTRO=humble

# 1. Install system dependencies, Gazebo Fortress, and scientific/graphics libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    python3-pip \
    python3-numpy \
    python3-matplotlib \
    python3-opencv \
    ros-humble-cv-bridge \
    ros-humble-simple-launch \
    ros-humble-ros-gz \
    ros-humble-ros-gz-sim \
    ros-humble-ros-gz-bridge \
    ros-humble-ros-gz-image \
    xvfb \
    mesa-utils \
    libgl1-mesa-dri \
    libgl1-mesa-glx \
    psmisc \
    && rm -rf /var/lib/apt/lists/*

# 2. Setup ROS 2 workspace and clone external BlueROV2 packages
WORKDIR /ros2_ws/src

RUN git clone https://github.com/CentraleNantesROV/bluerov2.git \
    && git clone https://github.com/CentraleNantesROV/thruster_manager.git \
    && git clone https://github.com/CentraleNantesROV/auv_control.git \
    && git clone https://github.com/oKermorgant/pose_to_tf.git

# 3. Optimization: disable heavy PointCloud2 sonar bridge to maximize simulation frame rate
RUN sed -i "s|bridges.append(GazeboBridge(f'{ns}/sonar/points'|# bridges.append(GazeboBridge(f'{ns}/sonar/points'|g" \
    /ros2_ws/src/bluerov2/bluerov2_description/launch/upload_bluerov2_launch.py

# 3B. Disable continuous camera rendering when not subscribed (still enableable via camera:=true)
RUN sed -i '/<sensor name="camera"/,/<\/sensor>/ s|<always_on>1</always_on>|<always_on>0</always_on>|g' \
    /ros2_ws/src/bluerov2/bluerov2_description/urdf/sensors.xacro

# 4. Copy sviluppo2 package to pre-build inside the image
COPY . /ros2_ws/src/sviluppo2

# 5. Build the entire ROS 2 workspace with symlink-install
WORKDIR /ros2_ws
RUN . /opt/ros/humble/setup.sh \
    && colcon build --symlink-install

# 6. Copy and configure entrypoint
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

WORKDIR /ros2_ws/src/sviluppo2

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

