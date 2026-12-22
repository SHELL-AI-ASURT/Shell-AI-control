# Running Control in Docker

This image builds the `control_test` ROS 2 package from `src/` on ROS 2 Humble. The default launch runs the velocity profiler, PID controller and pure pursuit controller without RViz or the live plotting window. It expects external path and odometry messages. It does not start Planning or a simulator.

## Build and run

Install Docker with the Compose plugin, then run these commands from the repository root.

```bash
docker compose build control
docker compose up control
```

Control can start while it waits for input. Stop it with Ctrl+C, then run `docker compose down` to remove the container.

To inspect the ROS graph in a second terminal while Control is running, use

```bash
docker compose exec control bash -c 'source /opt/ros/humble/setup.bash && source /control_ws/install/setup.bash && ros2 topic list'
```

## Run with Planning

Ask Planning for its image name, startup command, ROS distribution, DDS settings and topic contract. If its image starts the planner by default, use

```bash
export PLANNING_IMAGE=registry.example.com/team/planning:tag
export ROS_DOMAIN_ID=0
docker compose -f compose.yaml -f compose.planning.example.yaml up --build
```

Replace the example image with the actual image. Add any Planning-specific command, mounts or settings to your own Compose override. Both services share the default Compose network. ROS 2 discovery also depends on the middleware, network and compatible message definitions. Use the same ROS domain on all participants. If discovery fails, check DDS multicast and the team’s agreed network setup. Linux host networking is another option when both teams agree to use it.

The default launch uses `use_gazebo:=true` and remaps `/state` to `/odom`. It expects a valid TF transform between the odometry message’s parent and child frames for steering, and publishes `/cmd_vel` as a `geometry_msgs/msg/Twist`. For a different odometry topic, override the command, for example

```bash
docker compose run --rm control ros2 launch control_test control_headless.launch.py state_topic:=/vehicle/odom
```

`use_gazebo:=false` uses odometry orientation directly and publishes `/throttle` and `/steer` as `std_msgs/msg/Float32`. The default `/path` input is `nav_msgs/msg/Path` in the same coordinate frame as odometry. `/stop_signal` is `std_msgs/msg/Float32`. The control nodes calculate `/target_velocity` internally. Confirm topic rates, units, frame names, command ownership and stop behavior with Planning before integration. The existing PID code automatically clears a stop after a delay, so it must not be treated as an emergency-stop system.

The Planning code included in this branch has a global planner publishing `/path` as `nav_msgs/msg/Path` and optionally `/planned_path` as a custom message. Control consumes `/path`. Ensure only the intended planner publishes that topic and that any simulator consumes `/cmd_vel` appropriately. Verify the actual Planning image’s behavior with its team.

## Share the image

After testing, tag and push to the team’s registry using its assigned repository and tag. Alternatively, export the local image with `docker save -o shell-ai-control.tar shell-ai-control:local` and load it with `docker load -i shell-ai-control.tar`.
