import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'sviluppo2'

setup(
    name=package_name,
    version='0.0.1',
    # Automatically discover all Python modules inside the package directory
    packages=find_packages(exclude=['test']),
    data_files=[
        # Register the package marker in the ROS 2 ament resource index
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        # Install package.xml into the package share directory
        ('share/' + package_name, ['package.xml']),
        # Install launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maxbu',
    maintainer_email='max@todo.todo',
    description='Autonomous BlueROV2 controller with 360 Sonar, Compressed Vision, and Evolution Strategy',
    license='Apache-2.0',
    tests_require=['pytest'],
    # Entry points map terminal commands directly to Python main functions
    # Example format: 'command_name = package_name.script_name:main'
    entry_points={
        'console_scripts': [
            # Register console scripts for executables
            'test_node = sviluppo2.test_node:main',
            'sensor_node = sviluppo2.sensor_node:main',
            'motion_controller = sviluppo2.motion_controller:main',
            'episode_runner = sviluppo2.episode_runner:main',
            'evolution = sviluppo2.evolution:main',
        ],
    },
)

