#!/usr/bin/env python3
"""
Test node for verifying the sviluppo2 ROS 2 package setup.
"""

import rclpy
from rclpy.node import Node


class TestNode(Node):
    """
    A minimal ROS 2 test node.
    Inherits from rclpy.node.Node to integrate with the ROS 2 computation graph.
    """

    def __init__(self):
        # Initialize the base Node with the official node name registered in ROS 2
        super().__init__('test_node')

        # get_logger() provides formatted logging (INFO, WARN, ERROR) with timestamps
        self.get_logger().info('=== [sviluppo2] Test Node Initialized Successfully! ===')
        self.get_logger().info('ROS 2 Python environment is working correctly.')


def main(args=None):
    """
    Entry point function invoked by the console script.
    """
    # Initialize the ROS 2 communications middleware for this process
    rclpy.init(args=args)

    # Instantiate our custom node
    node = TestNode()

    # Log completion and destroy node cleanly
    node.get_logger().info('=== Test completed with success! Shutting down... ===')
    node.destroy_node()

    # Shutdown the ROS 2 middleware
    rclpy.shutdown()


if __name__ == '__main__':
    main()

