from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    """Launch the safety_node, wall_follow_node, gap_follow_node, and gym bridge from f1tenth_gym_ros."""

    config = os.path.join(
        get_package_share_directory('project_a4'),
        'config',
        'params.yaml'
    )

    safety_node = Node(
        package='project_a4',
        executable='safety_node',
        name='safety_node',
        output='screen',
        parameters=[config],
    )

    gap_follow_node = Node(
        package='project_a4',
        executable='gap_follow',
        name='gap_follow',
        output='screen',
        parameters=[config],
    )

    drive_control_node = Node(
        package='project_a4',
        executable='drive_control',
        name='drive_control',
        output='screen',
        parameters=[config],
    )

    return LaunchDescription([
        drive_control_node,
        safety_node,
        gap_follow_node,
    ])