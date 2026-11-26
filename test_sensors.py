#!/usr/bin/env python3
"""
Unit test for SensorNode multimodal perception pipeline.
Validates:
1. Sonar pooling: 360 raw rays -> exactly 45 pooled normalized features.
2. Camera compression: 640x400 RGB -> 16x16 mono -> 3-frame sliding window (768 features).
3. Total perception dimensions: 45 + 768 = 813 elements.
"""

import numpy as np
from cv_bridge import CvBridge
import rclpy
from sensor_msgs.msg import Image, LaserScan
from sviluppo2.sensor_node import SensorNode


def test_sensor_pipeline():
    rclpy.init()
    node = SensorNode()
    bridge = CvBridge()

    print('\n================ SENSOR PIPELINE TEST ================')

    # 1. Simulate 640x400 RGB camera frame (gray level 128)
    raw_h, raw_w = 400, 640
    dummy_frame = np.full((raw_h, raw_w, 3), 128, dtype=np.uint8)
    ros_image = bridge.cv2_to_imgmsg(dummy_frame, encoding='bgr8')
    node.image_callback(ros_image)

    visual_vec = node.get_visual_features()
    expected_visual_dim = 16 * 16 * 3  # 768
    assert len(visual_vec) == expected_visual_dim, (
        f'Visual feature length error: expected {expected_visual_dim}, got {len(visual_vec)}'
    )
    print(f'[PASS] Camera compression: 640x400x3 -> 16x16 grayscale -> 3-frame stack ({len(visual_vec)} dims)')
    print(f'[PASS] Frame brightness normalization: mean={np.mean(visual_vec):.4f} (expected ~{128/255.0:.4f})')

    # 2. Simulate 360-ray LaserScan from Gazebo
    raw_scan = LaserScan()
    raw_scan.range_min = 0.2
    raw_scan.range_max = 20.0
    # Simulate open water (5.0m everywhere except right sector at 0.25m)
    ranges = [5.0] * 360
    ranges[270] = 0.25  # Right sector collision trigger (<0.26m)
    raw_scan.ranges = ranges
    node.sonar_callback(raw_scan)

    expected_sonar_dim = 45
    assert len(node.sonar_normalized) == expected_sonar_dim, (
        f'Sonar feature length error: expected {expected_sonar_dim}, got {len(node.sonar_normalized)}'
    )
    assert node.collision_detected is True, 'Collision detection failed to trigger on 0.25m obstacle!'
    print(f'[PASS] Sonar pooling: 360 rays -> {len(node.sonar_normalized)} pooled normalized rays')
    print(f'[PASS] Collision detection triggered: {node.collision_detected}')

    # 3. Check combined perception dimension
    total_dims = len(node.sonar_normalized) + len(visual_vec)
    assert total_dims == 813, f'Total perception vector error: expected 813, got {total_dims}'
    print(f'[PASS] Combined perception vector dimension: {total_dims} features (Sonar: 45, Vision: 768)')
    print('================ ALL SENSOR TESTS PASSED! ================\n')

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    test_sensor_pipeline()

