#!/usr/bin/env python3
"""
Sensor processing node for BlueROV2.
Handles:
1. 360-degree sonar range scan pooling (360 -> 45 rays) and collision monitoring.
2. Front camera downsampling (640x400 RGB -> 16x16 grayscale) with a 3-frame sliding window (768 features).
3. Sensory feature fusion for neural network input.
"""

from collections import deque
import math
import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan


class SensorNode(Node):
    """
    ROS 2 Node responsible for multimodal sensory acquisition, preprocessing,
    and temporal stacking for neural network policy evaluation.
    """

    def __init__(self):
        super().__init__('sensor_node')

        # Sonar configuration constants
        self.target_sonar_rays = 45          # Compressed sonar representation for NN
        self.default_range_max = 20.0        # Default maximum range in meters
        self.collision_threshold = 0.4       # Distance in meters considered a collision

        # Camera configuration constants
        self.img_width = 16                  # Downsampled image width
        self.img_height = 16                 # Downsampled image height
        self.frame_pixels = self.img_width * self.img_height  # 256 pixels per frame
        self.window_size = 3                 # Temporal sliding window length (t-2, t-1, t)

        # Bridge tool for converting ROS Image messages to OpenCV format
        self.bridge = CvBridge()

        # State storage for processed sensor outputs
        self.sonar_normalized = np.ones(self.target_sonar_rays, dtype=np.float32)
        self.collision_detected = False
        self.last_sonar_received = False

        # Sliding window buffer storing the last 3 normalized frames (each of size 256)
        self.frame_buffer = deque(maxlen=self.window_size)
        self.last_image_received = False

        # Subscriber for 360-degree sonar
        self.sonar_sub = self.create_subscription(
            LaserScan,
            '/bluerov2/sonar',
            self.sonar_callback,
            10
        )

        # Subscriber for front-facing camera
        self.image_sub = self.create_subscription(
            Image,
            '/bluerov2/image',
            self.image_callback,
            10
        )

        # Periodic diagnostic timer (1 Hz)
        self.timer = self.create_timer(1.0, self.timer_callback)

        self.get_logger().info('=== [SensorNode] Listening to Sonar (360) and Camera (Sliding Window) ===')

    def sonar_callback(self, msg: LaserScan):
        """
        Processes incoming LaserScan messages:
        1. Normalizes distances to [0.0, 1.0].
        2. Detects collisions against the safety threshold.
        3. Pools rays down to exactly target_sonar_rays (45) using min-pooling per sector.
        """
        raw_ranges = msg.ranges
        num_raw = len(raw_ranges)
        range_max = msg.range_max if msg.range_max > 0.0 else self.default_range_max
        range_min = msg.range_min

        # Clean raw readings (handle inf and nan)
        cleaned = []
        collision = False

        for r in raw_ranges:
            if math.isnan(r) or r < range_min:
                cleaned.append(0.0)
            elif math.isinf(r) or r >= range_max:
                cleaned.append(1.0)
            else:
                cleaned.append(r / range_max)
                if r < self.collision_threshold:
                    collision = True

        cleaned_arr = np.array(cleaned, dtype=np.float32)

        # Pool down to exactly target_sonar_rays (45 values)
        # Taking the minimum per sector ensures conservative obstacle avoidance
        if num_raw >= self.target_sonar_rays:
            bin_size = num_raw // self.target_sonar_rays
            pooled = []
            for i in range(self.target_sonar_rays):
                sector = cleaned_arr[i * bin_size : (i + 1) * bin_size]
                pooled.append(np.min(sector) if len(sector) > 0 else 1.0)
            self.sonar_normalized = np.array(pooled, dtype=np.float32)
        else:
            self.sonar_normalized = cleaned_arr

        self.collision_detected = collision
        self.last_sonar_received = True

    def image_callback(self, msg: Image):
        """
        Processes incoming camera frames:
        1. Converts ROS image to grayscale (mono8).
        2. Downsamples to 16x16 using area interpolation.
        3. Normalizes pixel intensities to [0.0, 1.0].
        4. Pushes into sliding window buffer (3 frames = 768 elements).
        """
        try:
            # Convert ROS Image to OpenCV mono8 (grayscale, 1 byte per pixel)
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')

            # Downsample to 16x16. INTER_AREA provides smooth pixel averaging
            resized = cv2.resize(
                cv_img,
                (self.img_width, self.img_height),
                interpolation=cv2.INTER_AREA
            )

            # Normalize uint8 [0, 255] to float32 [0.0, 1.0] and flatten to 256 elements
            normalized_flat = (resized.astype(np.float32) / 255.0).flatten()

            # If queue is empty, fill with duplicates to ensure immediate 768-element readiness
            if len(self.frame_buffer) == 0:
                for _ in range(self.window_size):
                    self.frame_buffer.append(normalized_flat.copy())
            else:
                self.frame_buffer.append(normalized_flat)

            self.last_image_received = True

        except Exception as exc:
            self.get_logger().error(f'Error processing camera frame: {exc}')

    def get_visual_features(self) -> np.ndarray:
        """
        Returns the stacked 3-frame temporal vector (768 elements).
        Order: [frame_t-2, frame_t-1, frame_t]
        """
        if len(self.frame_buffer) == 0:
            return np.zeros(self.frame_pixels * self.window_size, dtype=np.float32)
        return np.concatenate(list(self.frame_buffer))

    def timer_callback(self):
        """
        Diagnostic logger printing sensory fusion metrics.
        """
        sonar_ok = self.last_sonar_received
        image_ok = self.last_image_received

        if not sonar_ok or not image_ok:
            self.get_logger().info(
                f'Waiting for sensors... Sonar: {"OK" if sonar_ok else "WAIT"}, '
                f'Camera: {"OK" if image_ok else "WAIT"}'
            )
            return

        # Visual feature vector (768 elements)
        visual_vec = self.get_visual_features()
        visual_len = len(visual_vec)
        avg_brightness = np.mean(visual_vec)

        # Sonar cardinal readings (from our 45 pooled rays)
        rays = len(self.sonar_normalized)
        front_d = self.sonar_normalized[0] * self.default_range_max
        left_d = self.sonar_normalized[rays // 4] * self.default_range_max
        back_d = self.sonar_normalized[rays // 2] * self.default_range_max
        right_d = self.sonar_normalized[(3 * rays) // 4] * self.default_range_max

        status = 'COLLISION!' if self.collision_detected else 'CLEAR'

        # Fused vector length (Sonar 45 + Vision 768 = 813)
        fused_len = rays + visual_len

        self.get_logger().info(
            f'[Perception] Fused: {fused_len} dims (Sonar: {rays}, Vision: {visual_len}) | '
            f'Status: {status} | Brightness: {avg_brightness:.2f} | '
            f'Front: {front_d:.1f}m, Left: {left_d:.1f}m, Back: {back_d:.1f}m, Right: {right_d:.1f}m'
        )


def main(args=None):
    """
    Main entry point for sensor_node.
    """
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
