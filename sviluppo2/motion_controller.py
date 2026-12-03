#!/usr/bin/env python3
"""
4-DOF motion controller for BlueROV2.

Translates normalized policy outputs [-1, +1] for [surge, sway, heave, yaw]
into clamped Wrench messages published to /{namespace}/wrench for thruster_manager.
"""

from typing import Optional
from geometry_msgs.msg import Wrench
import numpy as np
import rclpy
from rclpy.node import Node


class MotionController:
    """Publishes 4-DOF force/torque Wrench commands to thruster_manager."""

    def __init__(self, node: Optional[Node] = None, namespace: str = 'bluerov2'):
        self.owns_node = node is None
        self.node = Node('motion_controller') if self.owns_node else node
        self.namespace = namespace.strip('/')

        # Physical force (N) and torque (N*m) limits
        self.max_surge_force = 25.0
        self.max_sway_force = 25.0
        self.max_heave_force = 25.0
        self.max_yaw_torque = 10.0

        # Feedforward buoyancy trim (-1.1 N along Z to counter positive buoyancy)
        self.buoyancy_trim_force = -1.1

        self.wrench_pub = self.node.create_publisher(Wrench, f'/{self.namespace}/wrench', 10)

    def send_cmd(self, surge: float, sway: float, heave: float, yaw: float, apply_trim: bool = True):
        """Publishes a clamped 4-DOF Wrench command (inputs expected in [-1, 1])."""
        msg = Wrench()
        msg.force.x = float(np.clip(surge, -1.0, 1.0) * self.max_surge_force)
        msg.force.y = float(np.clip(sway, -1.0, 1.0) * self.max_sway_force)

        heave_cmd = float(np.clip(heave, -1.0, 1.0) * self.max_heave_force)
        if apply_trim:
            heave_cmd += self.buoyancy_trim_force
        msg.force.z = float(np.clip(heave_cmd, -self.max_heave_force, self.max_heave_force))

        msg.torque.x = 0.0
        msg.torque.y = 0.0
        msg.torque.z = float(np.clip(yaw, -1.0, 1.0) * self.max_yaw_torque)
        self.wrench_pub.publish(msg)

    def stop(self):
        """Zeroes all thrust and torque demands (keeps buoyancy trim)."""
        self.send_cmd(0.0, 0.0, 0.0, 0.0)

    def destroy_node(self):
        if self.owns_node:
            self.node.destroy_node()


def main(args=None):
    rclpy.init(args=args)
    controller = MotionController()
    try:
        controller.stop()
        rclpy.spin(controller.node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        controller.stop()
        controller.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
