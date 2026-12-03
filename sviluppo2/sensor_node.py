#!/usr/bin/env python3
"""
ROS 2 perception base node for BlueROV2.

Handles odometry tracking in local arena coordinates and builds the 8-dim
body-frame navigation vector (target unit direction, normalized distance,
linear velocity, yaw rate). Also serves as the base class where future real
sensor -> 3D point cloud adapters (sonar, depth camera, LiDAR) can attach.
"""

from typing import Tuple
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Converts a quaternion (qx, qy, qz, qw) into a 3x3 rotation matrix R (body -> world)."""
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)

    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)

    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    return np.array(
        [[r00, r01, r02],
         [r10, r11, r12],
         [r20, r21, r22]],
        dtype=np.float64,
    )


def build_nav_observation(
    pos_local: np.ndarray,
    quat_world: np.ndarray,
    linear_vel_body: np.ndarray,
    angular_vel_z: float,
    target_local: np.ndarray,
    target_ref_range: float = 5.0,
) -> np.ndarray:
    """
    Builds the 8-dim navigation observation in robot body frame:
      [0:3] unit vector pointing to the target (ux forward, uy left, uz up)
      [3]   normalized target distance in [0, 1] (clipped at target_ref_range)
      [4:7] body linear velocity (vx, vy, vz) normalized by 1.5 m/s
      [7]   yaw rate (omega_z) normalized by 1.0 rad/s
    """
    delta_world = np.asarray(target_local, dtype=np.float64) - pos_local
    dist = float(np.linalg.norm(delta_world))

    R = quat_to_rot_matrix(
        float(quat_world[0]), float(quat_world[1]), float(quat_world[2]), float(quat_world[3])
    )
    delta_body = R.T @ delta_world

    if dist > 1e-4:
        target_dir = delta_body / dist
    else:
        target_dir = np.zeros(3, dtype=np.float64)

    norm_dist = np.array([np.clip(dist / target_ref_range, 0.0, 1.0)], dtype=np.float64)

    kinematics = np.array(
        [
            np.clip(linear_vel_body[0] / 1.5, -1.0, 1.0),
            np.clip(linear_vel_body[1] / 1.5, -1.0, 1.0),
            np.clip(linear_vel_body[2] / 1.5, -1.0, 1.0),
            np.clip(angular_vel_z / 1.0, -1.0, 1.0),
        ],
        dtype=np.float64,
    )

    return np.concatenate([target_dir, norm_dist, kinematics]).astype(np.float64)


class SensorNode(Node):
    """
    Base ROS 2 node for BlueROV2 state acquisition.
    Subscribes to /{namespace}/odom and converts world poses to local arena coordinates.
    """

    def __init__(
        self,
        node_name: str = 'sensor_node',
        use_sim_time: bool = True,
        namespace: str = 'bluerov2',
        arena_origin: Tuple[float, float] = (0.0, 0.0),
    ):
        overrides = [
            rclpy.parameter.Parameter('use_sim_time', rclpy.parameter.Parameter.Type.BOOL, use_sim_time)
        ]
        super().__init__(node_name, parameter_overrides=overrides)

        self.namespace = namespace.strip('/')
        self.arena_origin = np.array([float(arena_origin[0]), float(arena_origin[1]), 0.0], dtype=np.float64)

        self.default_range_max = 20.0
        self.target_ref_range = 5.0

        # Robot state in local arena frame (world_pos - arena_origin)
        self.pos_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.quat_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0
        self.has_odom = False

        self.odom_sub = self.create_subscription(Odometry, f'/{self.namespace}/odom', self.odom_callback, 10)

        if node_name == 'sensor_node':
            self.timer = self.create_timer(1.0, self.timer_callback)
            self.get_logger().info(f'=== [SensorNode:{self.namespace}] Odometry node running ===')

    def odom_callback(self, msg: Odometry):
        pos = msg.pose.pose.position
        self.pos_world = np.array([pos.x, pos.y, pos.z], dtype=np.float64) - self.arena_origin

        quat = msg.pose.pose.orientation
        self.quat_world = np.array([quat.x, quat.y, quat.z, quat.w], dtype=np.float64)

        lin = msg.twist.twist.linear
        self.linear_vel_body = np.array([lin.x, lin.y, lin.z], dtype=np.float64)
        self.angular_vel_z = float(msg.twist.twist.angular.z)
        self.has_odom = True

    def reset_buffers(self):
        """Resets transient velocity state between episodes."""
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

    def get_nav_observation(self, target_world: np.ndarray) -> np.ndarray:
        """Returns the 8-dim body-frame navigation observation towards target_world."""
        return build_nav_observation(
            pos_local=self.pos_world,
            quat_world=self.quat_world,
            linear_vel_body=self.linear_vel_body,
            angular_vel_z=self.angular_vel_z,
            target_local=target_world,
            target_ref_range=self.target_ref_range,
        )

    def timer_callback(self):
        if not self.has_odom:
            self.get_logger().info('Waiting for /odom...')
            return
        p = self.pos_world
        self.get_logger().info(f'[SensorNode:{self.namespace}] Pos=[{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]m')


def main(args=None):
    rclpy.init(args=args)
    node = SensorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
