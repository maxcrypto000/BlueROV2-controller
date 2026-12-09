#!/usr/bin/env python3
"""
Gazebo Fortress Open Ocean launch file for BlueROV2 3D navigation.

Supports:
  - 1 arena (GUI visualization with visual pillars & sensors) or K parallel arenas (headless training)
  - Optional GPU sensors/IMU disable (sensors:=false) and pillar disable (obstacle:=false) for fast synthetic training
  - Persistent ROS 2 /world/ocean/set_pose service bridge for low-latency teleportation
  - Per-arena BlueROV2 + thruster_manager spawning
"""

import os
from simple_launch import SimpleLauncher, GazeboBridge
from sviluppo2.environment import get_arena_configs

sl = SimpleLauncher()

sl.declare_arg('gui', default_value=True, description='Launch Gazebo GUI window')
sl.declare_arg('spawn', default_value=True, description='Spawn BlueROV2')
sl.declare_arg('rtf', default_value='-1.0', description='Real time factor: 1.0=real-time, 0.0=unthrottled, -1.0=auto')
sl.declare_arg('target_x', default_value='3.5', description='Target X coordinate')
sl.declare_arg('target_y', default_value='1.5', description='Target Y coordinate')
sl.declare_arg('target_z', default_value='-1.5', description='Target Z coordinate')
sl.declare_arg('obstacle', default_value=True, description='Spawn obstacle pillar')
sl.declare_arg('obs_x', default_value='1.8', description='Obstacle X coordinate')
sl.declare_arg('obs_y', default_value='0.7', description='Obstacle Y coordinate')
sl.declare_arg('obs_z', default_value='-1.5', description='Obstacle Z coordinate')
sl.declare_arg('obs_r', default_value='0.3', description='Obstacle radius')
sl.declare_arg('obs_h', default_value='5.0', description='Obstacle height (emerges +1.0m above surface)')
sl.declare_arg('render_engine', default_value='ogre2', description='Rendering engine (ogre2 for GPU/EGL or ogre)')
sl.declare_arg('num_arenas', default_value='1', description='Number of parallel arenas (1 or 4)')
sl.declare_arg('num_pillars', default_value='6', description='Number of visual obstacle pillars per arena (default 6; increase for large custom maps)')
sl.declare_arg('arena_spacing', default_value='50.0', description='Distance along X between parallel arenas (m)')
sl.declare_arg('camera', default_value=True, description='Enable camera ROS-Gazebo bridge (false for faster sonar training)')
sl.declare_arg('sensors', default_value=True, description='Enable Gazebo IMU & Sensors/OGRE2 plugins (false for fast headless synthetic training)')


def _parse_bool(val) -> bool:
    """Safely parses ROS 2 launch arguments that may arrive as bool or string."""
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ('true', '1', 'yes')


def generate_world_sdf(
    output_path: str,
    target_pos=(3.5, 1.5, -1.5),
    obstacle: bool = True,
    obs_pos=(1.8, 0.7, -1.5),
    obs_r: float = 0.3,
    obs_h: float = 5.0,
    rtf: float = 0.0,
    step_size: float = 0.02,
    render_engine: str = 'ogre2',
    num_arenas: int = 1,
    arena_spacing: float = 50.0,
    sensors: bool = True,
    num_pillars: int = 6,
):
    tx, ty, tz = target_pos
    ox, oy, oz = obs_pos

    obstacle_sdf = ""
    if obstacle:
        default_positions = [
            (1.6, 0.0, oz),
            (0.0, 1.8, oz),
            (-1.6, 0.0, oz),
            (0.0, -1.8, oz),
            (1.8, 1.8, oz),
            (-1.8, -1.8, oz),
        ]
        total_pillars = max(1, int(num_pillars))
        while len(default_positions) < total_pillars:
            default_positions.append((100.0, 100.0, -100.0))
        pillar_positions = default_positions[:total_pillars]
        arenas = get_arena_configs(num_arenas, arena_spacing)
        pillars_xml = []
        for arena in arenas:
            ax, ay = arena['origin']
            prefix = arena['pillar_prefix']
            for i, (px, py, pz) in enumerate(pillar_positions, 1):
                p_name = f"{prefix}_{i}"
                pillars_xml.append(f"""
    <!-- {p_name}: Vertical Cylinder (Static, with collision and visual) -->
    <model name="{p_name}">
      <static>true</static>
      <pose>{ax + px:.3f} {ay + py:.3f} {pz:.3f} 0 0 0</pose>
      <link name="pillar_link">
        <collision name="pillar_collision">
          <geometry>
            <cylinder>
              <radius>{obs_r:.3f}</radius>
              <length>{obs_h:.3f}</length>
            </cylinder>
          </geometry>
        </collision>
        <visual name="pillar_visual">
          <geometry>
            <cylinder>
              <radius>{obs_r:.3f}</radius>
              <length>{obs_h:.3f}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.85 0.15 0.15 1.0</ambient>
            <diffuse>0.85 0.20 0.20 1.0</diffuse>
            <specular>0.40 0.40 0.40 1.0</specular>
          </material>
        </visual>
      </link>
    </model>""")

        if num_arenas <= 1:
            # Visual 3D OBB archetype slots (hidden at z=-100 until teleported by EpisodeRunner)
            box_specs = [
                ('obstacle_box_bar_1',      0.45, 3.20, 0.55, '0.95 0.45 0.10 1.0'),
                ('obstacle_box_bar_2',      0.45, 3.20, 0.55, '0.95 0.45 0.10 1.0'),
                ('obstacle_box_bar_3',      0.45, 3.20, 0.55, '0.95 0.45 0.10 1.0'),
                ('obstacle_box_overhang_1', 0.45, 3.40, 2.20, '0.70 0.20 0.85 1.0'),
                ('obstacle_box_overhang_2', 0.45, 3.40, 2.20, '0.70 0.20 0.85 1.0'),
                ('obstacle_box_overhang_3', 0.45, 3.40, 2.20, '0.70 0.20 0.85 1.0'),
                ('obstacle_box_sill_1',     0.45, 3.40, 1.95, '0.90 0.72 0.10 1.0'),
                ('obstacle_box_sill_2',     0.45, 3.40, 1.95, '0.90 0.72 0.10 1.0'),
                ('obstacle_box_sill_3',     0.45, 3.40, 1.95, '0.90 0.72 0.10 1.0'),
            ] + [
                (f'obstacle_box_wall_{i}',  0.45, 3.60, 3.80, '0.18 0.52 0.62 0.95')
                for i in range(1, 13)
            ]
            for bname, bsx, bsy, bsz, rgba in box_specs:
                pillars_xml.append(f"""
    <model name="{bname}">
      <static>true</static>
      <pose>100.0 100.0 -100.0 0 0 0</pose>
      <link name="box_link">
        <collision name="box_collision">
          <geometry><box><size>{bsx:.3f} {bsy:.3f} {bsz:.3f}</size></box></geometry>
        </collision>
        <visual name="box_visual">
          <geometry><box><size>{bsx:.3f} {bsy:.3f} {bsz:.3f}</size></box></geometry>
          <material>
            <ambient>{rgba}</ambient>
            <diffuse>{rgba}</diffuse>
          </material>
        </visual>
      </link>
    </model>""")

            pillars_xml.append("""
    <!-- Visual-only Seafloor Plane (hidden at z=-100 unless 3D obstacles mode is active) -->
    <model name="seafloor_plane">
      <static>true</static>
      <pose>0.0 0.0 -100.0 0 0 0</pose>
      <link name="floor_link">
        <visual name="floor_visual">
          <geometry><box><size>50.0 50.0 0.04</size></box></geometry>
          <material>
            <ambient>0.55 0.42 0.25 0.35</ambient>
            <diffuse>0.55 0.42 0.25 0.35</diffuse>
          </material>
        </visual>
      </link>
    </model>""")

            if sensors:
                # Above-water-only buoy (Z in [+1.0, +2.2]m) so Gazebo gpu_ray sonar NEVER hits it
                pillars_xml.append(f"""
    <!-- Visual-only Above-Water Target Buoy (invisible to underwater gpu_ray sonar) -->
    <model name="target_marker">
      <static>true</static>
      <pose>{tx:.3f} {ty:.3f} 0.000 0 0 0</pose>
      <link name="target_link">
        <visual name="target_buoy_sphere">
          <pose>0 0 1.2 0 0 0</pose>
          <geometry>
            <sphere>
              <radius>0.26</radius>
            </sphere>
          </geometry>
          <material>
            <ambient>0.10 0.95 0.25 1.0</ambient>
            <diffuse>0.10 0.95 0.25 1.0</diffuse>
            <emissive>0.05 0.65 0.15 1.0</emissive>
          </material>
        </visual>
        <visual name="target_buoy_mast">
          <pose>0 0 1.7 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>0.05</radius>
              <length>1.0</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.10 0.95 0.25 0.85</ambient>
            <diffuse>0.10 0.95 0.25 0.85</diffuse>
          </material>
        </visual>
      </link>
    </model>""")
            else:
                pillars_xml.append(f"""
    <!-- Visual-only Target Marker (no collision, exact 0.55m arrival zone + surface beacon) -->
    <model name="target_marker">
      <static>true</static>
      <pose>{tx:.3f} {ty:.3f} {tz:.3f} 0 0 0</pose>
      <link name="target_link">
        <visual name="target_core">
          <geometry>
            <sphere>
              <radius>0.22</radius>
            </sphere>
          </geometry>
          <material>
            <ambient>0.10 0.95 0.25 1.0</ambient>
            <diffuse>0.10 0.95 0.25 1.0</diffuse>
            <emissive>0.05 0.65 0.15 1.0</emissive>
          </material>
        </visual>
        <visual name="target_halo">
          <geometry>
            <sphere>
              <radius>0.55</radius>
            </sphere>
          </geometry>
          <material>
            <ambient>0.10 0.95 0.25 0.25</ambient>
            <diffuse>0.10 0.95 0.25 0.25</diffuse>
          </material>
        </visual>
        <visual name="target_beacon">
          <pose>0 0 1.5 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>0.04</radius>
              <length>3.0</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.10 0.95 0.25 0.70</ambient>
            <diffuse>0.10 0.95 0.25 0.70</diffuse>
          </material>
        </visual>
      </link>
    </model>""")

        obstacle_sdf = "\n".join(pillars_xml)
    sensors_sdf = ""
    if sensors:
        sensors_sdf = f"""
    <plugin filename="ignition-gazebo-imu-system" name="ignition::gazebo::systems::Imu"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
      <render_engine>{render_engine}</render_engine>
    </plugin>"""

    sdf = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="ocean">
    <scene>
      <grid>false</grid>
    </scene>

    <physics name="physics_engine" type="ode">
      <max_step_size>{step_size}</max_step_size>
      <real_time_factor>{rtf}</real_time_factor>
    </physics>

    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>{sensors_sdf}
    <plugin filename="ignition-gazebo-buoyancy-system" name="ignition::gazebo::systems::Buoyancy">
      <graded_buoyancy>
        <default_density>1000</default_density>
        <density_change>
          <above_depth>0</above_depth>
          <density>1</density>
        </density_change>
      </graded_buoyancy>
    </plugin>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>1 1 1 1</diffuse>
      <specular>0.5 0.5 0.5 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <!-- Ocean surface plane -->
    <model name="water_plane">
      <static>true</static>
      <link name="link">
        <visual name="water_plane">
          <geometry>
            <plane>
              <size>500 500</size>
              <normal>0 0 1</normal>
            </plane>
          </geometry>
          <material>
            <ambient>0 0 1 0.5</ambient>
            <diffuse>0 0 1 0.5</diffuse>
            <specular>0 0 1 0.5</specular>
          </material>
        </visual>
      </link>
    </model>
{obstacle_sdf}
  </world>
</sdf>
"""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(sdf)


def launch_setup():
    gui = _parse_bool(sl.arg('gui'))
    spawn = _parse_bool(sl.arg('spawn'))
    rtf_arg = float(sl.arg('rtf'))
    tx = float(sl.arg('target_x'))
    ty = float(sl.arg('target_y'))
    tz = float(sl.arg('target_z'))
    obs_enabled = _parse_bool(sl.arg('obstacle'))
    ox = float(sl.arg('obs_x'))
    oy = float(sl.arg('obs_y'))
    oz = float(sl.arg('obs_z'))
    obs_r = float(sl.arg('obs_r'))
    obs_h = float(sl.arg('obs_h'))
    render_eng = str(sl.arg('render_engine'))
    num_arenas = int(sl.arg('num_arenas'))
    arena_spacing = float(sl.arg('arena_spacing'))
    camera_enabled = _parse_bool(sl.arg('camera'))
    camera_str = 'true' if camera_enabled else 'false'
    sensors_enabled = _parse_bool(sl.arg('sensors'))
    num_pillars = max(1, int(sl.arg('num_pillars')))

    effective_rtf = rtf_arg if rtf_arg >= 0.0 else (1.0 if gui else 0.0)

    # 1. Generate ocean SDF with target and obstacle pillars across all arenas
    world_path = "/tmp/open_ocean_target.sdf"
    generate_world_sdf(
        world_path,
        target_pos=(tx, ty, tz),
        obstacle=obs_enabled,
        obs_pos=(ox, oy, oz),
        obs_r=obs_r,
        obs_h=obs_h,
        rtf=effective_rtf,
        step_size=0.02,
        render_engine=render_eng,
        num_arenas=num_arenas,
        arena_spacing=arena_spacing,
        sensors=sensors_enabled,
        num_pillars=num_pillars,
    )

    # 2. Launch Gazebo Fortress
    gz_args = "-r" if gui else "-r -s"
    sl.gz_launch(world_path, gz_args)

    # 3. Create clock, ocean current, and persistent set_pose service bridge
    bridges = [
        GazeboBridge.clock(),
        GazeboBridge('/ocean_current', '/current', 'geometry_msgs/Vector3', GazeboBridge.ros2gz)
    ]
    sl.create_gz_bridge(bridges)
    sl.node(
        'ros_gz_bridge',
        'parameter_bridge',
        name='set_pose_bridge',
        arguments=['/world/ocean/set_pose@ros_gz_interfaces/srv/SetEntityPose'],
    )

    # 4. Spawn BlueROV2 + thruster_manager for each arena
    if spawn:
        for arena in get_arena_configs(num_arenas, arena_spacing):
            ns = arena['namespace']
            ax, ay = arena['origin']
            sl.include(
                'bluerov2_description',
                'upload_bluerov2_launch.py',
                launch_arguments={
                    'namespace': ns,
                    'x': f'{ax:.2f}',
                    'y': f'{ay:.2f}',
                    'z': '-1.0',
                    'yaw': '0.0',
                    'camera': camera_str,
                },
            )

            # Explicit parameters override bluerov2_control YAML whose root key is hardcoded to /bluerov2/thruster_manager
            with sl.group(ns=ns):
                tm_params = {
                    'control_frame': f'{ns}/base_link',
                    'publish_joint_state': True,
                    'tam.deadzone': 1.0,
                    'tam.max_thrust': 40.0,
                    'tam.min_thrust': -40.0,
                    'tam.thruster_prefix': '',
                    'tam.use_gz_plugin': True,
                    'use_sim_time': True,
                }
                sl.node('thruster_manager', 'thruster_manager_node', parameters=[tm_params])

    return sl.launch_description()


generate_launch_description = sl.launch_description(launch_setup)

