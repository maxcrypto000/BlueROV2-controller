#!/usr/bin/env python3
"""
Sensor processing node for BlueROV2.
Centralized perception module handling:
1. Sonar 360-degree scanning pooled down to 45 normalized rays.
2. Camera downsampling (16x16 grayscale) and 3-frame sliding window (768 features).
3. Odometry & IMU tracking (position, orientation quaternion, linear/angular velocities).
4. Relative 3D target coordinate transformation into robot body frame.
5. Construction of the full 820-dimensional input vector for neural network policies.
"""

from collections import deque
import math
import cv2
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """
    Converts a quaternion (qx, qy, qz, qw) into a 3x3 orthonormal rotation matrix R.
    """
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)

    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)

    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    return np.array([[r00, r01, r02],
                     [r10, r11, r12],
                     [r20, r21, r22]], dtype=np.float64)


class SensorNode(Node):
    """
    Authoritative ROS 2 perception node and base class for sensor acquisition.
    """

    def __init__(self, node_name: str = 'sensor_node', use_sim_time: bool = True):
        overrides = [rclpy.parameter.Parameter('use_sim_time', rclpy.parameter.Parameter.Type.BOOL, use_sim_time)]
        super().__init__(node_name, parameter_overrides=overrides)

        # Sonar constants
        self.target_sonar_rays = 45
        self.default_range_max = 20.0
        self.collision_threshold = 0.4

        # Camera constants
        self.img_dim = 16
        self.frame_pixels = self.img_dim * self.img_dim  # 256
        self.window_size = 3                             # 3 frames = 768 elements

        self.bridge = CvBridge()

        # Target reference range for distance normalization (meters)
        self.target_ref_range = 5.0

        # Buffers and state
        self.sonar_normalized = np.ones(self.target_sonar_rays, dtype=np.float32)
        self.frame_buffer = deque(maxlen=self.window_size)
        self.collision_detected = False

        # Odometry state
        self.pos_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.quat_world = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

        # Stream readiness flags
        self.has_sonar = False
        self.has_image = False
        self.has_odom = False

        # Subscriptions
        self.sonar_sub = self.create_subscription(LaserScan, '/bluerov2/sonar', self.sonar_callback, 10)
        self.image_sub = self.create_subscription(Image, '/bluerov2/image', self.image_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/bluerov2/odom', self.odom_callback, 10)

        # Diagnostic timer (only active if instantiated directly as sensor_node)
        if node_name == 'sensor_node':
            self.timer = self.create_timer(1.0, self.timer_callback)
            self.get_logger().info('=== [SensorNode] Perception Node Running ===')

    def sonar_callback(self, msg: LaserScan):
        raw_ranges = msg.ranges
        num_raw = len(raw_ranges)
        range_max = msg.range_max if msg.range_max > 0.0 else self.default_range_max
        range_min = msg.range_min

        cleaned = []
        collision = False
        for r in raw_ranges:
            if math.isnan(r) or math.isinf(r) or r >= range_max:
                cleaned.append(1.0)
            elif r < range_min:
                cleaned.append(0.0)
                collision = True
            else:
                cleaned.append(r / range_max)
                if r < self.collision_threshold:
                    collision = True

        cleaned_arr = np.array(cleaned, dtype=np.float32)

        # Min-pooling down to exactly 45 rays
        if num_raw >= self.target_sonar_rays:
            bin_size = num_raw // self.target_sonar_rays
            pooled = [np.min(cleaned_arr[i * bin_size : (i + 1) * bin_size]) for i in range(self.target_sonar_rays)]
            self.sonar_normalized = np.array(pooled, dtype=np.float32)
        else:
            self.sonar_normalized = cleaned_arr

        self.collision_detected = collision
        self.has_sonar = True

    def image_callback(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            resized = cv2.resize(cv_img, (self.img_dim, self.img_dim), interpolation=cv2.INTER_AREA)
            normalized_flat = (resized.astype(np.float32) / 255.0).flatten()

            if len(self.frame_buffer) == 0:
                for _ in range(self.window_size):
                    self.frame_buffer.append(normalized_flat.copy())
            else:
                self.frame_buffer.append(normalized_flat)

            self.has_image = True
        except Exception as exc:
            self.get_logger().error(f'Image processing error: {exc}')

    def odom_callback(self, msg: Odometry):
        pos = msg.pose.pose.position
        self.pos_world = np.array([pos.x, pos.y, pos.z], dtype=np.float64)

        quat = msg.pose.pose.orientation
        self.quat_world = np.array([quat.x, quat.y, quat.z, quat.w], dtype=np.float64)

        lin = msg.twist.twist.linear
        self.linear_vel_body = np.array([lin.x, lin.y, lin.z], dtype=np.float64)
        self.angular_vel_z = float(msg.twist.twist.angular.z)

        self.has_odom = True

    def reset_buffers(self):
        """
        Resets perception buffers and transient kinematic state between episodes.
        """
        self.frame_buffer.clear()
        self.sonar_normalized = np.ones(self.target_sonar_rays, dtype=np.float32)
        self.collision_detected = False
        self.linear_vel_body = np.zeros(3, dtype=np.float64)
        self.angular_vel_z = 0.0

    def get_visual_features(self) -> np.ndarray:
        if len(self.frame_buffer) == 0:
            return np.zeros(self.frame_pixels * self.window_size, dtype=np.float32)
        return np.concatenate(list(self.frame_buffer))

    def get_observation(self, target_world: np.ndarray) -> np.ndarray:
        """
        Builds the complete 820-dimensional input vector:
        - 45 Sonar features
        - 768 Camera sliding window features
        - 3 Relative target direction in body frame
        - 4 Kinematic velocity states
        """
        # 1. Sonar (45)
        sonar_feats = self.sonar_normalized

        # 2. Camera (768)
        cam_feats = self.get_visual_features()

        # 3. Relative Target Vector in Body Frame scaled by reference range (3 features: [-1.0, 1.0])
        delta_world = np.asarray(target_world, dtype=np.float64) - self.pos_world
        R = quat_to_rot_matrix(
            self.quat_world[0], self.quat_world[1], self.quat_world[2], self.quat_world[3]
        )
        delta_body = R.T @ delta_world
        target_feat = np.clip(delta_body / self.target_ref_range, -1.0, 1.0)

        # 4. Kinematics (4)
        kinematics = np.array([
            np.clip(self.linear_vel_body[0] / 1.5, -1.0, 1.0),
            np.clip(self.linear_vel_body[1] / 1.5, -1.0, 1.0),
            np.clip(self.linear_vel_body[2] / 1.5, -1.0, 1.0),
            np.clip(self.angular_vel_z / 1.0, -1.0, 1.0),
        ], dtype=np.float32)

        return np.concatenate([sonar_feats, cam_feats, target_feat, kinematics]).astype(np.float64)

    def get_nav_observation(self, target_world: np.ndarray) -> np.ndarray:
        """
        Builds a compact 8-dimensional navigation observation vector:
        1. Target direction unit vector in robot body frame (3 dims, in [-1.0, +1.0]):
           - u_x: forward (+) / backward (-) -> maps directly to Surge
           - u_y: left (+) / right (-)       -> maps directly to Sway / Yaw
           - u_z: up (+) / down (-)          -> maps directly to Heave
        2. Normalized distance to target (1 dim, in [0.0, 1.0]):
           - dist / target_ref_range
        3. Kinematic velocities in body frame (4 dims, in [-1.0, +1.0]):
           - v_x, v_y, v_z, omega_z
        """
        delta_world = np.asarray(target_world, dtype=np.float64) - self.pos_world
        dist = float(np.linalg.norm(delta_world))

        R = quat_to_rot_matrix(
            self.quat_world[0], self.quat_world[1], self.quat_world[2], self.quat_world[3]
        )
        delta_body = R.T @ delta_world

        if dist > 1e-4:
            target_dir = delta_body / dist
        else:
            target_dir = np.zeros(3, dtype=np.float64)

        norm_dist = np.array([np.clip(dist / self.target_ref_range, 0.0, 1.0)], dtype=np.float64)

        kinematics = np.array([
            np.clip(self.linear_vel_body[0] / 1.5, -1.0, 1.0),
            np.clip(self.linear_vel_body[1] / 1.5, -1.0, 1.0),
            np.clip(self.linear_vel_body[2] / 1.5, -1.0, 1.0),
            np.clip(self.angular_vel_z / 1.0, -1.0, 1.0),
        ], dtype=np.float64)

        return np.concatenate([target_dir, norm_dist, kinematics]).astype(np.float64)

    def get_sonar_nav_observation(self, target_world: np.ndarray) -> np.ndarray:
        """
        Builds a 53-dimensional sonar + navigation observation vector:
        1. Sonar normalized ranges (45 dims, in [0.0, 1.0]):
           - 45 min-pooled rays covering 360 degrees
        2. Target direction unit vector in robot body frame (3 dims, in [-1.0, +1.0]):
           - u_x: forward (+) / backward (-) -> maps to Surge
           - u_y: left (+) / right (-)       -> maps to Sway / Yaw
           - u_z: up (+) / down (-)          -> maps to Heave
        3. Normalized distance to target (1 dim, in [0.0, 1.0]):
           - dist / target_ref_range
        4. Kinematic velocities in body frame (4 dims, in [-1.0, +1.0]):
           - v_x, v_y, v_z, omega_z
        """
        sonar_feats = self.sonar_normalized

        delta_world = np.asarray(target_world, dtype=np.float64) - self.pos_world
        dist = float(np.linalg.norm(delta_world))

        R = quat_to_rot_matrix(
            self.quat_world[0], self.quat_world[1], self.quat_world[2], self.quat_world[3]
        )
        delta_body = R.T @ delta_world

        if dist > 1e-4:
            target_dir = delta_body / dist
        else:
            target_dir = np.zeros(3, dtype=np.float64)

        norm_dist = np.array([np.clip(dist / self.target_ref_range, 0.0, 1.0)], dtype=np.float64)

        kinematics = np.array([
            np.clip(self.linear_vel_body[0] / 1.5, -1.0, 1.0),
            np.clip(self.linear_vel_body[1] / 1.5, -1.0, 1.0),
            np.clip(self.linear_vel_body[2] / 1.5, -1.0, 1.0),
            np.clip(self.angular_vel_z / 1.0, -1.0, 1.0),
        ], dtype=np.float64)

        return np.concatenate([sonar_feats, target_dir, norm_dist, kinematics]).astype(np.float64)

    def timer_callback(self):
        sonar_ok = self.has_sonar
        image_ok = self.has_image
        odom_ok = self.has_odom

        if not (sonar_ok and image_ok and odom_ok):
            self.get_logger().info(
                f'Waiting for sensors... Sonar: {"OK" if sonar_ok else "WAIT"}, '
                f'Camera: {"OK" if image_ok else "WAIT"}, Odom: {"OK" if odom_ok else "WAIT"}'
            )
            return

        obs = self.get_observation(np.array([4.0, 0.0, -2.0]))
        status = 'COLLISION!' if self.collision_detected else 'CLEAR'
        self.get_logger().info(f'[SensorNode] Observation: {len(obs)} dims | Status: {status} | Pos Z: {self.pos_world[2]:.2f}m')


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
