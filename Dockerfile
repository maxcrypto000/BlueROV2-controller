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

# 3C. Add motorized 2-DOF precession gimbal (roll X + pitch Y, +/-45 deg) to Ping360 sonar for 360-deg 3D perception
RUN python3 -c "from pathlib import Path; \
    sx = Path('/ros2_ws/src/bluerov2/bluerov2_description/urdf/sensors.xacro'); \
    s = sx.read_text(); \
    old_link = '<link name=\"\${ns}/sonar\">\n    <visual>'; \
    new_link = '<link name=\"\${ns}/sonar_gimbal\">\n    <inertial>\n      <mass value=\"0.005\"/>\n      <inertia ixx=\"0.0005\" ixy=\"0.0\" ixz=\"0.0\" iyy=\"0.0005\" iyz=\"0.0\" izz=\"0.0005\"/>\n    </inertial>\n</link>\n\n<joint name=\"sonar_roll\" type=\"revolute\">\n    <parent link=\"\${ns}/base_link\"/>\n    <child link=\"\${ns}/sonar_gimbal\"/>\n    <origin xyz=\"0.0 0.0 0.35\" rpy=\"0 0 0\"/>\n    <axis xyz=\"1 0 0\"/>\n    <limit effort=\"100\" velocity=\"5.0\" lower=\"\${-pi/4}\" upper=\"\${pi/4}\"/>\n    <dynamics damping=\"0.8\"/>\n</joint>\n\n<link name=\"\${ns}/sonar\">\n    <inertial>\n      <mass value=\"0.015\"/>\n      <inertia ixx=\"0.001\" ixy=\"0.0\" ixz=\"0.0\" iyy=\"0.001\" iyz=\"0.0\" izz=\"0.001\"/>\n    </inertial>\n    <visual>'; \
    assert old_link in s, 'sonar link not found'; s = s.replace(old_link, new_link, 1); \
    old_joint = '<joint name=\"sonar\" type=\"fixed\">\n    <parent link=\"\${ns}/base_link\"/>\n    <child link=\"\${ns}/sonar\"/>\n    <origin xyz=\"0.135 -0.108 0.118\"/>\n</joint>'; \
    new_joint = '<joint name=\"sonar\" type=\"revolute\">\n    <parent link=\"\${ns}/sonar_gimbal\"/>\n    <child link=\"\${ns}/sonar\"/>\n    <origin xyz=\"0 0 0\" rpy=\"0 0 0\"/>\n    <axis xyz=\"0 1 0\"/>\n    <limit effort=\"100\" velocity=\"5.0\" lower=\"\${-pi/4}\" upper=\"\${pi/4}\"/>\n    <dynamics damping=\"0.8\"/>\n</joint>'; \
    assert old_joint in s, 'sonar fixed joint not found'; s = s.replace(old_joint, new_joint, 1); \
    old_vert = '<vertical>\n            <samples>10</samples>\n            <resolution>1</resolution>\n            <min_angle>-0.1</min_angle>\n            <max_angle>0.1</max_angle>\n          </vertical>'; \
    new_vert = '<vertical>\n            <samples>1</samples>\n            <resolution>1</resolution>\n            <min_angle>0.0</min_angle>\n            <max_angle>0.0</max_angle>\n          </vertical>'; \
    assert old_vert in s, 'sonar vertical scan block not found'; s = s.replace(old_vert, new_vert, 1); \
    old_plug = '<plugin filename=\"gz-sim-joint-position-controller-system\" name=\"gz::sim::systems::JointPositionController\">\n        <joint_name>tilt</joint_name>'; \
    new_plug = '<plugin filename=\"gz-sim-joint-position-controller-system\" name=\"gz::sim::systems::JointPositionController\">\n        <joint_name>sonar_roll</joint_name>\n        <p_gain>10.</p_gain>\n        <i_gain>0.2</i_gain>\n        <d_gain>0.1</d_gain>\n        <i_max>10</i_max>\n        <i_min>-10</i_min>\n    </plugin>\n</gazebo>\n\n<gazebo>\n    <plugin filename=\"gz-sim-joint-position-controller-system\" name=\"gz::sim::systems::JointPositionController\">\n        <joint_name>sonar</joint_name>\n        <p_gain>10.</p_gain>\n        <i_gain>0.2</i_gain>\n        <d_gain>0.1</d_gain>\n        <i_max>10</i_max>\n        <i_min>-10</i_min>\n    </plugin>\n</gazebo>\n\n<gazebo>\n    ' + old_plug; \
    assert old_plug in s, 'tilt JointPositionController plugin not found'; s = s.replace(old_plug, new_plug, 1); \
    sx.write_text(s); \
    ul = Path('/ros2_ws/src/bluerov2/bluerov2_description/launch/upload_bluerov2_launch.py'); \
    u = ul.read_text(); \
    old_br = \"bridges.append(GazeboBridge(f'/model/{ns}/joint/tilt/0/cmd_pos',\n                                     'cmd_tilt', 'std_msgs/Float64', GazeboBridge.ros2gz))\"; \
    new_br = old_br + \"\n        bridges.append(GazeboBridge(f'/model/{ns}/joint/sonar/0/cmd_pos',\n                                     'cmd_sonar_tilt', 'std_msgs/Float64', GazeboBridge.ros2gz))\n        bridges.append(GazeboBridge(f'/model/{ns}/joint/sonar_roll/0/cmd_pos',\n                                     'cmd_sonar_roll', 'std_msgs/Float64', GazeboBridge.ros2gz))\"; \
    assert old_br in u, 'cmd_tilt bridge not found'; u = u.replace(old_br, new_br, 1); \
    ul.write_text(u)"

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

