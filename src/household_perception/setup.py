from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'household_perception'

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (os.path.join('share', package_name, 'weights'), glob('weights/*.onnx')),
    (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    (os.path.join('share', package_name, 'scripts'), glob('scripts/*.sh')),
]

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Teleoperated and proud',
    maintainer_email='noreply@github.com',
    description='TensorRT and ONNX Runtime YOLO11m-seg object detection and tabletop cleanup nodes for NVIDIA GPUs (RTX / Jetson Orin)',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'yolo_detector = household_perception.yolo_detector_node:main',
            'test_yolo_trt = household_perception.test_inference:main',
            'build_trt_engine = household_perception.trt_engine:cli_build',
            'grasp_bridge = household_perception.grasp_bridge:main',
            'dropoff_bridge = household_perception.dropoff_bridge:main',
            'clean_kitchen_table = household_perception.clean_table_node:main',
        ],
    },
)
