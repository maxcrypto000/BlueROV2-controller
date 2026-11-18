#!/usr/bin/env python3
"""
Unit test for MotionController node.
Validates:
1. Message construction and correct Wrench scaling.
2. Clamping of over-actuation inputs outside [-1.0, 1.0].
3. Verification of publication on /bluerov2/wrench.
"""

from geometry_msgs.msg import Wrench
import rclpy
from rclpy.node import Node
from sviluppo2.motion_controller import MotionController


def test_motion_controller():
    rclpy.init()
    controller = MotionController()

    print('\n================ MOTION CONTROLLER TEST ================')

    # Test 1: Verify Wrench publication and topic setup
    received_wrenches = []

    # Temporary test subscriber to capture published messages
    test_node = Node('wrench_tester')
    test_node.create_subscription(
        Wrench,
        '/bluerov2/wrench',
        lambda msg: received_wrenches.append(msg),
        10
    )

    # Send 50% surge forward (expected Fx = 0.5 * 25.0 = 12.5 N)
    controller.send_cmd(surge=0.5, sway=0.0, heave=0.0, yaw=0.0)
    rclpy.spin_once(test_node, timeout_sec=0.2)

    assert len(received_wrenches) > 0, 'No Wrench message received on /bluerov2/wrench!'
    latest = received_wrenches[-1]
    assert abs(latest.force.x - 12.5) < 1e-4, f'Expected Fx=12.5, got {latest.force.x}'
    print(f'[PASS] Surge command test: input=0.5 -> Fx={latest.force.x} N (expected 12.5 N)')

    # Test 2: Input clamping (protecting against out-of-bounds values like 2.5 or -3.0)
    received_wrenches.clear()
    controller.send_cmd(surge=2.5, sway=-3.0, heave=1.5, yaw=-2.0)
    rclpy.spin_once(test_node, timeout_sec=0.2)

    assert len(received_wrenches) > 0
    latest = received_wrenches[-1]
    assert abs(latest.force.x - 25.0) < 1e-4, f'Surge clamp failed: {latest.force.x}'
    assert abs(latest.force.y - (-25.0)) < 1e-4, f'Sway clamp failed: {latest.force.y}'
    assert abs(latest.force.z - 25.0) < 1e-4, f'Heave clamp failed: {latest.force.z}'
    assert abs(latest.torque.z - (-10.0)) < 1e-4, f'Yaw clamp failed: {latest.torque.z}'
    print('[PASS] Over-actuation clamping: values outside [-1.0, 1.0] safely saturated to limits')

    # Test 3: Emergency stop method
    received_wrenches.clear()
    controller.stop()
    rclpy.spin_once(test_node, timeout_sec=0.2)

    assert len(received_wrenches) > 0
    latest = received_wrenches[-1]
    assert latest.force.x == 0.0 and latest.force.y == 0.0 and latest.force.z == 0.0
    assert latest.torque.z == 0.0
    print('[PASS] Emergency stop: all forces and torques zeroed')

    print('================ ALL MOTION TESTS PASSED! ================\n')

    controller.destroy_node()
    test_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    test_motion_controller()

