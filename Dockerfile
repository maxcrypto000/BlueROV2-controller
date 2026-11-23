# ==============================================================================
# Dockerfile per BlueROV2 Navigation & Evolution Strategy (sviluppo2)
# ROS 2 Humble + Ignition Gazebo Fortress + BlueROV2 + Thruster Manager
# ==============================================================================

FROM osrf/ros:humble-desktop

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV ROS_DISTRO=humble

# 1. Installazione dipendenze di sistema, Gazebo Fortress e librerie scientifiche/grafiche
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

# 2. Setup workspace ROS 2 e download pacchetti BlueROV2 esterni
WORKDIR /ros2_ws/src

RUN git clone https://github.com/CentraleNantesROV/bluerov2.git \
    && git clone https://github.com/CentraleNantesROV/thruster_manager.git \
    && git clone https://github.com/CentraleNantesROV/auv_control.git \
    && git clone https://github.com/oKermorgant/pose_to_tf.git

# 3. Ottimizzazione: disattivazione bridge PointCloud2 pesante per massimizzare il frame-rate
RUN sed -i "s|bridges.append(GazeboBridge(f'{ns}/sonar/points'|# bridges.append(GazeboBridge(f'{ns}/sonar/points'|g" \
    /ros2_ws/src/bluerov2/bluerov2_description/launch/upload_bluerov2_launch.py

# 3B. Disattivazione rendering continuo della telecamera quando non sottoscritta (resta attivabile con camera:=true)
RUN sed -i '/<sensor name="camera"/,/<\/sensor>/ s|<always_on>1</always_on>|<always_on>0</always_on>|g' \
    /ros2_ws/src/bluerov2/bluerov2_description/urdf/sensors.xacro

# 4. Copia del pacchetto sviluppo2 per pre-compilazione nell'immagine
COPY . /ros2_ws/src/sviluppo2

# 5. Compilazione dell'intero workspace ROS 2 con symlink-install
WORKDIR /ros2_ws
RUN . /opt/ros/humble/setup.sh \
    && colcon build --symlink-install

# 6. Copia e configurazione entrypoint
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

WORKDIR /ros2_ws/src/sviluppo2

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

