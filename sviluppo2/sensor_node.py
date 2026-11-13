#!/usr/bin/env python3
"""
Sensor processing node for BlueROV2.
Handles 360-degree sonar range scanning, normalization, and collision checking.
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class SensorNode(Node):
    """
    ROS 2 Node responsible for subscribing to the BlueROV2 sonar topic,
    normalizing distances into [0.0, 1.0] for the neural network input layer,
    and monitoring collision thresholds.
    """

    def __init__(self):
        super().__init__('sensor_node')

        # Sonar configuration constants
        self.expected_num_rays = 45          # 360 degrees divided by ~0.14 rad
        self.default_range_max = 20.0        # Default maximum range in meters
        self.collision_threshold = 0.4       # Distance in meters considered a collision

        # Storage for processed sonar state
        self.sonar_normalized = np.ones(self.expected_num_rays, dtype=np.float32)
        self.collision_detected = False
        self.last_msg_received = False

        # Create a ROS 2 subscriber to /bluerov2/sonar
        # QoS history depth is 10 (standard reliable buffer)
        self.sonar_sub = self.create_subscription(
            LaserScan,
            '/bluerov2/sonar',
            self.sonar_callback,
            10
        )

        # Create a periodic timer (1 Hz) to log telemetry summary to terminal
        self.timer = self.create_timer(1.0, self.timer_callback)

        self.get_logger().info('=== [SensorNode] Listening to /bluerov2/sonar (360 degrees) ===')

    def sonar_callback(self, msg: LaserScan):
        """
        Callback triggered whenever a new LaserScan message arrives from the sonar.
        Normalizes the range values and checks for potential collisions.
        """
        raw_ranges = msg.ranges
        num_readings = len(raw_ranges)
        range_max = msg.range_max if msg.range_max > 0.0 else self.default_range_max
        range_min = msg.range_min

        # Temporary array for normalized values
        normalized = []
        collision = False

        for r in raw_ranges:
            # Handle invalid readings (nan) or out-of-range / infinite readings (open water)
            if math.isnan(r) or r < range_min:
                normalized.append(0.0)
            elif math.isinf(r) or r >= range_max:
                # Open water, no obstacle detected within range
                normalized.append(1.0)
            else:
                # Valid obstacle detected within range: normalize to [0.0, 1.0]
                norm_val = r / range_max
                normalized.append(norm_val)

                # Check if this reading violates the safety threshold
                if r < self.collision_threshold:
                    collision = True

        self.sonar_normalized = np.array(normalized, dtype=np.float32)
        self.collision_detected = collision
        self.last_msg_received = True

    def timer_callback(self):
        """
        Periodic diagnostic timer (1 Hz) printing cardinal sector summaries.
        """
        if not self.last_msg_received:
            self.get_logger().info('Waiting for first sonar message on /bluerov2/sonar...')
            return

        total_rays = len(self.sonar_normalized)
        if total_rays == 0:
            return

        # Indices corresponding to cardinal directions (counter-clockwise from front)
        # Index 0: Front (0 rad)
        # Index total_rays//4: Left (~pi/2 rad)
        # Index total_rays//2: Back (~pi rad)
        # Index 3*total_rays//4: Right (~3pi/2 rad)
        front_dist = self.sonar_normalized[0] * self.default_range_max
        left_dist = self.sonar_normalized[total_rays // 4] * self.default_range_max
        back_dist = self.sonar_normalized[total_rays // 2] * self.default_range_max
        right_dist = self.sonar_normalized[(3 * total_rays) // 4] * self.default_range_max

        status = 'COLLISION!' if self.collision_detected else 'CLEAR'

        self.get_logger().info(
            f'Sonar [{total_rays} rays] | Status: {status} | '
            f'Front: {front_dist:.1f}m | Left: {left_dist:.1f}m | '
            f'Back: {back_dist:.1f}m | Right: {right_dist:.1f}m | '
            f'Min Norm: {np.min(self.sonar_normalized):.2f}'
        )


def main(args=None):
    """
    Main entry point for sensor_node.
    """
    rclpy.init(args=args)
    node = SensorNode()

    try:
        # Keep the node running, processing incoming callbacks
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
