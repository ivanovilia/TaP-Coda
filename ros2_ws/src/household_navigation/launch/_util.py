"""Helpers shared by the household_navigation launch files."""
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch.actions import IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
import os


def include_if_available(pkg: str, launch_file: str, hint: str, launch_arguments=None):
    """Include <pkg>/launch/<launch_file> if the package is installed, else log a hint."""
    try:
        share = get_package_share_directory(pkg)
    except PackageNotFoundError:
        return LogInfo(msg=f'[household_navigation] package {pkg} not found: {hint}')
    path = os.path.join(share, 'launch', launch_file)
    if not os.path.exists(path):
        # The Unitree SDK installs launch.py directly in its share directory.
        root_launch = os.path.join(share, launch_file)
        if not os.path.isfile(root_launch):
            return LogInfo(msg=f'[household_navigation] {launch_file} not found in {share}: {hint}')
        path = root_launch
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=(launch_arguments or {}).items())
