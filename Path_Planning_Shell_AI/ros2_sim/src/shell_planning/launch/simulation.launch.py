import os
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction, IncludeLaunchDescription
from launch.conditions import UnlessCondition, IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    use_gazebo = LaunchConfiguration('use_gazebo')
    map_name = LaunchConfiguration('map_name')
    use_external_control = LaunchConfiguration('use_external_control')
    launch_control = LaunchConfiguration('launch_control')
    use_local_planner = LaunchConfiguration('use_local_planner')
    local_only = LaunchConfiguration('local_only')
    surprise_obstacles = LaunchConfiguration('surprise_obstacles')
    wet_weather = LaunchConfiguration('wet_weather')
    drive = LaunchConfiguration('drive')
    sensor_range_m = LaunchConfiguration('sensor_range_m')

    # Dynamic remapping for Global Planner:
    # - When local_only:=true, Global Planner is COMPLETELY SHUT OFF (zero preloaded map!).
    # - When use_local_planner:=true (with global), Global Planner publishes to /global_path & /global_planned_path.
    gp_path_topic = PythonExpression(["'/global_path' if '", use_local_planner, "' == 'true' else '/path'"])
    gp_traj_topic = PythonExpression(["'/global_planned_path' if '", use_local_planner, "' == 'true' else '/planned_path'"])
    gp_obs_topic = PythonExpression(["'/no_obstacles' if '", surprise_obstacles, "' == 'true' else '/obstacles'"])

    run_static_loc = PythonExpression(["'", use_gazebo, "' != 'true' and '", drive, "' != 'true'"])
    run_rviz_car = PythonExpression(["'", use_gazebo, "' != 'true' and '", drive, "' == 'true'"])
    run_fake_ctrl = PythonExpression(["'", use_external_control, "' != 'true' and '", drive, "' != 'true'"])
    run_local = PythonExpression(["'", use_local_planner, "' == 'true' or '", local_only, "' == 'true'"])

    actions = [
        DeclareLaunchArgument(
            'use_gazebo',
            default_value='false',
            description='Set to true when running with Ignition Gazebo (disables fake_localization so Gazebo /odom is used)'
        ),
        DeclareLaunchArgument(
            'local_only',
            default_value='false',
            description='Set to true to shut OFF Global Planner completely and drive 100% blind using only live 25m local boundaries & obstacles'
        ),
        DeclareLaunchArgument(
            'drive',
            default_value='false',
            description='Set to true (with use_gazebo:=false) to drive a kinematic Ackermann car directly in RViz'
        ),
        DeclareLaunchArgument(
            'sensor_range_m',
            default_value='25.0',
            description='Simulated LiDAR/Perception obstacle detection range [m] for Local Planner'
        ),
        DeclareLaunchArgument(
            'use_external_control',
            default_value='false',
            description='Set to true when using an external controller (e.g. control_test) to disable fake_control'
        ),
        DeclareLaunchArgument(
            'launch_control',
            default_value='false',
            description='Set to true to launch control_test (PID + Pure Pursuit) together with the planner'
        ),
        DeclareLaunchArgument(
            'use_local_planner',
            default_value='false',
            description='Set to true to enable the 20 Hz Frenet Local Planner (Global -> /global_path -> Local -> /path -> Control)'
        ),
        DeclareLaunchArgument(
            'surprise_obstacles',
            default_value='false',
            description='Set to true (with use_local_planner:=true) to hide obstacles from Global Planner so Local Planner dodges them live'
        ),
        DeclareLaunchArgument(
            'wet_weather',
            default_value='false',
            description='Set to true for light-rain lateral acceleration cap (2027 Rules Art. 52)'
        ),
        DeclareLaunchArgument(
            'map_name',
            default_value='map1',
            description='Track map to load in fake_perception: "map1" (New Shell Circuit Alpha), "map2" (New Shell Circuit Beta), or "gazebo" (Exact Gazebo track.dae)'
        ),

        # 1. Fake Perception (Publishes selected track & cylinder obstacles)
        Node(
            package='shell_test_nodes',
            executable='fake_perception',
            name='fake_perception',
            parameters=[{'map_name': map_name}],
            output='screen'
        ),

        # 2a. Static Fake Localization (Only when use_gazebo:=false AND drive:=false)
        Node(
            package='shell_test_nodes',
            executable='fake_localization',
            name='fake_localization',
            condition=IfCondition(run_static_loc)
        ),

        # 2b. RViz Ackermann Car Simulator (When use_gazebo:=false AND drive:=true)
        Node(
            package='shell_test_nodes',
            executable='rviz_car_sim',
            name='rviz_car_sim',
            condition=IfCondition(run_rviz_car),
            output='screen'
        ),

        # 3. Ackermann Path-Tracking Controller (Follows /planned_path using /odom -> publishes /cmd_vel)
        # Disabled when use_external_control:=true OR drive:=true
        Node(
            package='shell_test_nodes',
            executable='fake_control',
            name='fake_control',
            condition=IfCondition(run_fake_ctrl),
            output='screen'
        ),

        # 4. Global Planner (COMPLETELY DISABLED when local_only:=true!)
        Node(
            package='shell_planning',
            executable='global_planner',
            name='global_planner',
            condition=UnlessCondition(local_only),
            remappings=[
                ('/path', gp_path_topic),
                ('/planned_path', gp_traj_topic),
                ('/obstacles', gp_obs_topic),
            ],
            output='screen'
        ),

        # 4b. Local Planner (20 Hz Rolling-Horizon Frenet Optimal Trajectory + Behavioral FSM)
        Node(
            package='shell_planning',
            executable='local_planner',
            name='local_planner',
            condition=IfCondition(run_local),
            parameters=[{
                'local_only': ParameterValue(local_only, value_type=bool),
                'wet_weather': ParameterValue(wet_weather, value_type=bool),
                'sensor_range_m': ParameterValue(sensor_range_m, value_type=float),
            }],
            output='screen'
        ),

        # 5. Planner Visualizer (Markers for RViz)
        Node(
            package='shell_visualization',
            executable='planner_visualizer',
            name='planner_visualizer'
        ),

        # 7. Fake Supervisor (Sends Start Signal)
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package='shell_test_nodes',
                    executable='fake_supervisor',
                    name='fake_supervisor',
                    output='screen'
                )
            ]
        ),
    ]

    # 6. Optional auto-inclusion of the control_test launch file (PID + Pure Pursuit)
    try:
        ctrl_share = get_package_share_directory('control_test')
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(ctrl_share, 'launch', 'control_launch.py')
                ),
                launch_arguments={'use_gazebo': use_gazebo}.items(),
                condition=IfCondition(launch_control)
            )
        )
    except PackageNotFoundError:
        pass

    return LaunchDescription(actions)