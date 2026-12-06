from glob import glob

from setuptools import find_packages, setup

package_name = 'household_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Teleoperated and proud',
    maintainer_email='noreply@github.com',
    description='Point-LIO odometry bridge, L2 scan, mapping and Nav2 configs',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'lio_odom_bridge = household_navigation.lio_odom_bridge:main',
            'pcd_to_map = household_navigation.pcd_to_map:main',
            'save_location = household_navigation.save_location:main',
            'map_recorder = household_navigation.map_recorder:main',
            'poi_editor = household_navigation.poi_editor:main',
            'poi_monitor = household_navigation.poi_monitor:main',
            'visual_yaw_odom = household_navigation.visual_yaw_odom:main',
            'yolo_detector = household_navigation.yolo_detector:main',
            'fine_align = household_navigation.fine_align_node:main',
        ],
    },
)
