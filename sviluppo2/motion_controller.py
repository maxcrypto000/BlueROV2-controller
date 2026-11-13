#!/usr/bin/env python3
"""
Motion controller node for BlueROV2.
Translates normalized 4-DOF neural network commands [-1.0, +1.0]
into physical forces/torques (Wrench messages) dispatched to thruster_manager.
"""

import time
from geometry_msgs.msg import Wrench
import rclpy
from rclpy.node import Node


class MotionController(Node):
    """
    ROS 2 Node providing an actuation abstraction layer for BlueROV2.
    Converts high-level Surge, Sway, Heave, and Yaw demands into 6-DOF Wrench commands.
    """

    def __init__(self):
        super().__init__('motion_controller')

        # Maximum physical force and torque limits
        self.max_surge_force = 25.0       # Forward/Backward force in Newtons
        self.max_sway_force = 25.0        # Lateral left/right force in Newtons
        self.max_heave_force = 25.0       # Vertical ascent/descent force in Newtons
        self.max_yaw_torque = 10.0        # Angular turning torque in Newton-meters

        # Publisher to /bluerov2/wrench
        # thruster_manager listens to this topic and allocates forces to all 6 thrusters
        self.wrench_pub = self.create_publisher(
            Wrench,
            '/bluerov2/wrench',
            10
        )

        self.get_logger().info('=== [MotionController] Initialized: Publishing to /bluerov2/wrench ===')

    def send_cmd(self, surge: float, sway: float, heave: float, yaw: float):
        """
        Sends normalized 4-DOF commands to the thruster manager.

        Args:
            surge: Normalized forward/backward command in [-1.0, +1.0]
            sway:  Normalized lateral left/right command in [-1.0, +1.0]
            heave: Normalized vertical up/down command in [-1.0, +1.0]
            yaw:   Normalized rotational yaw command in [-1.0, +1.0]
        """
        # Clamp inputs strictly to [-1.0, 1.0] to prevent physical over-actuation
        s_clamped = max(-1.0, min(1.0, float(surge)))
        y_clamped = max(-1.0, min(1.0, float(sway)))
        h_clamped = max(-1.0, min(1.0, float(heave)))
        w_clamped = max(-1.0, min(1.0, float(yaw)))

        # Build ROS 2 Wrench message
        msg = Wrench()
        msg.force.x = s_clamped * self.max_surge_force   # Surge (body X)
        msg.force.y = y_clamped * self.max_sway_force    # Sway  (body Y)
        msg.force.z = h_clamped * self.max_heave_force   # Heave (body Z)
        msg.torque.z = w_clamped * self.max_yaw_torque   # Yaw   (around Z)

        # Roll and Pitch are left at 0.0 (restoring buoyancy handles hydrodynamic stability)
        msg.torque.x = 0.0
        msg.torque.y = 0.0

        self.wrench_pub.publish(msg)

    def stop(self):
        """
        Safety emergency stop: publishes zero force and torque to all axes.
        """
        self.send_cmd(0.0, 0.0, 0.0, 0.0)


def run_demo_maneuver(node: MotionController):
    """
    Executes a calibrated test routine demonstrating each degree of freedom.
    """
    node.get_logger().info('>>> STARTING MANEUVER TEST ROUTINE <<<')

    maneuvers = [
        ('SURGE FORWARD (50%)', 0.5, 0.0, 0.0, 0.0, 2.0),
        ('SURGE BACKWARD (50%)', -0.5, 0.0, 0.0, 0.0, 2.0),
        ('SWAY RIGHT (50%)', 0.0, 0.5, 0.0, 0.0, 2.0),
        ('SWAY LEFT (50%)', 0.0, -0.5, 0.0, 0.0, 2.0),
        ('HEAVE DOWN / DIVE (50%)', 0.0, 0.0, -0.5, 0.0, 2.0),
        ('YAW TURN (50%)', 0.0, 0.0, 0.0, 0.5, 2.0),
    ]

    for name, surge, sway, heave, yaw, duration in maneuvers:
        node.get_logger().info(f'Executing: {name} for {duration}s...')
        start_time = time.time()
        # Publish commands at 10 Hz throughout the duration
        while time.time() - start_time < duration and rclpy.ok():
            node.send_cmd(surge, sway, heave, yaw)
            time.sleep(0.1)

    node.get_logger().info('Maneuvers completed. Stopping thrusters...')
    node.stop()
    node.get_logger().info('>>> MANEUVER TEST COMPLETE <<<')


def main(args=None):
    """
    Main entry point for motion_controller.
    """
    rclpy.init(args=args)
    node = MotionController()

    try:
        # Run test maneuver sequence
        run_demo_maneuver(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

