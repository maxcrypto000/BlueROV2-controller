#!/usr/bin/env python3
"""
Motion controller module for BlueROV2.
Translates normalized 4-DOF neural network commands [-1.0, +1.0]
into physical forces/torques (Wrench messages) dispatched to thruster_manager.
Can be run as a standalone node or imported as an actuation controller inside other nodes.
"""

import time
from typing import Optional
from geometry_msgs.msg import Wrench
import numpy as np
import rclpy
from rclpy.node import Node


class MotionController:
    """
    Actuation controller for BlueROV2.
    Dispatches 4-DOF Wrench demands to /bluerov2/wrench for thruster allocation.
    """

    def __init__(self, node: Optional[Node] = None, namespace: str = 'bluerov2'):
        # If no external node provided, instantiate a dedicated Node
        self.owns_node = node is None
        self.node = Node('motion_controller') if self.owns_node else node
        self.namespace = namespace.strip('/')

        # Physical force limits
        self.max_surge_force = 25.0
        self.max_sway_force = 25.0
        self.max_heave_force = 25.0
        self.max_yaw_torque = 10.0

        # Feedforward buoyancy compensation trim force (-1.1 N on Z axis)
        self.buoyancy_trim_force = -1.1

        # Publisher for Wrench (namespaced)
        self.wrench_pub = self.node.create_publisher(Wrench, f'/{self.namespace}/wrench', 10)

    def send_cmd(self, surge: float, sway: float, heave: float, yaw: float, apply_trim: bool = True):
        """
        Sends clamped 4-DOF forces/torques to thruster_manager.
        Includes feedforward buoyancy trim compensation (-1.1 N on Z axis) so heave=0 maintains depth.
        """
        msg = Wrench()
        msg.force.x = float(np.clip(surge, -1.0, 1.0) * self.max_surge_force)
        msg.force.y = float(np.clip(sway, -1.0, 1.0) * self.max_sway_force)
        
        heave_cmd = float(np.clip(heave, -1.0, 1.0) * self.max_heave_force)
        if apply_trim:
            heave_cmd += self.buoyancy_trim_force
        msg.force.z = float(np.clip(heave_cmd, -self.max_heave_force, self.max_heave_force))

        msg.torque.z = float(np.clip(yaw, -1.0, 1.0) * self.max_yaw_torque)
        msg.torque.x = 0.0
        msg.torque.y = 0.0
        self.wrench_pub.publish(msg)

    def stop(self):
        """
        Zeroes all physical thrust and torque demands.
        """
        self.send_cmd(0.0, 0.0, 0.0, 0.0)

    def destroy_node(self):
        """
        Destroys the internal node if owned by this controller instance.
        """
        if self.owns_node:
            self.node.destroy_node()


def run_demo_maneuver(controller: MotionController):
    """
    Executes a test routine demonstrating each degree of freedom.
    """
    logger = controller.node.get_logger()
    logger.info('>>> STARTING MANEUVER TEST ROUTINE <<<')

    maneuvers = [
        ('SURGE FORWARD (50%)', 0.5, 0.0, 0.0, 0.0, 2.0),
        ('SURGE BACKWARD (50%)', -0.5, 0.0, 0.0, 0.0, 2.0),
        ('SWAY RIGHT (50%)', 0.0, 0.5, 0.0, 0.0, 2.0),
        ('SWAY LEFT (50%)', 0.0, -0.5, 0.0, 0.0, 2.0),
        ('HEAVE DOWN / DIVE (50%)', 0.0, 0.0, -0.5, 0.0, 2.0),
        ('YAW TURN (50%)', 0.0, 0.0, 0.0, 0.5, 2.0),
    ]

    for name, surge, sway, heave, yaw, duration in maneuvers:
        logger.info(f'Executing: {name} for {duration}s...')
        start_time = time.time()
        while time.time() - start_time < duration and rclpy.ok():
            controller.send_cmd(surge, sway, heave, yaw)
            time.sleep(0.1)

    logger.info('Maneuvers completed. Stopping thrusters...')
    controller.stop()
    logger.info('>>> MANEUVER TEST COMPLETE <<<')


def main(args=None):
    rclpy.init(args=args)
    controller = MotionController()

    try:
        run_demo_maneuver(controller)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        controller.stop()
        if controller.owns_node:
            controller.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
