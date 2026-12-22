from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    state_topic = LaunchConfiguration('state_topic')
    use_gazebo = LaunchConfiguration('use_gazebo')
    state_remap = [('/state', state_topic)]
    mode = ParameterValue(use_gazebo, value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('state_topic', default_value='/odom'),
        DeclareLaunchArgument('use_gazebo', default_value='true'),
        Node(package='control_test', executable='velocity_profile',
             name='velocity_profiler', remappings=state_remap, output='screen',
             parameters=[{'max_speed': 4.16667, 'max_lateral_acceleration': 0.6,
                          'max_acceleration': 1.5, 'max_braking': 1.0}]),
        Node(package='control_test', executable='pid_node', name='pid_node',
             parameters=[{'use_gazebo': mode, 'enable_plot': False}],
             remappings=state_remap, output='screen'),
        Node(package='control_test', executable='pure_node', name='pure_node',
             parameters=[{'use_gazebo': mode}], remappings=state_remap,
             output='screen'),
    ])
