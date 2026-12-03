import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'sviluppo2'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test', 'tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maxbu',
    maintainer_email='max@todo.todo',
    description='Autonomous BlueROV2 3D obstacle avoidance with sensor-agnostic point cloud encoding and OpenAI-ES',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sensor_node = sviluppo2.sensor_node:main',
            'motion_controller = sviluppo2.motion_controller:main',
            'episode_runner = sviluppo2.episode_runner:main',
            'evolution = sviluppo2.evolution:main',
        ],
    },
)
