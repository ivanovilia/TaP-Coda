from glob import glob

from setuptools import find_packages, setup

package_name = 'household_base'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/udev', glob('udev/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Teleoperated and proud',
    maintainer_email='noreply@github.com',
    description='Swerve base and torso lift drivers',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'swerve_driver = household_base.swerve_driver_node:main',
            'lift_driver = household_base.lift_driver_node:main',
            'wheel_test = household_base.wheel_test:main',
        ],
    },
)
