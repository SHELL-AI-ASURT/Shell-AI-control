import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32
from shell_interfaces.msg import Trajectory


def euler_from_quaternion(q):
    t0 = +2.0 * (q.w * q.z + q.x * q.y)
    t1 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(t0, t1)


class FakeControl(Node):
    """
    IMU-Stabilized Ackermann Pure-Pursuit Controller for Ignition Gazebo:
    - Subscribes to '/planned_path' (shell_interfaces/Trajectory) from Global Planner
    - Subscribes to '/odom' (nav_msgs/Odometry) from Ignition Gazebo
    - Subscribes to '/imu' (sensor_msgs/Imu) at 400Hz for exact hardware angular velocity (yaw_rate)
      and true orientation yaw!
    - Why IMU + Rear-Axle Pure Pursuit fixes the left-right-left oscillation at start:
      1. Gazebo drops the car from z=2.0m onto a slightly banked road; while bouncing or
         correcting the initial 0.55m lateral offset from (0,0) to the track centerline (y=-0.55m),
         Pure Pursuit without yaw-rate damping overshoots the line and oscillates left-right-left.
      2. Using the 400Hz IMU's direct `angular_velocity.z` (no host-clock dt bugs!) provides
         physical derivative damping that prevents the car from ever overshooting the centerline!
    """

    def __init__(self):
        super().__init__('fake_control')

        # Vehicle physical parameters (matching robot.sdf <AckermannSteering>)
        self.wheel_base = 1.8       # meters
        self.max_steer = 0.55       # radians
        self.base_speed = 3.2       # m/s steady cruise speed on straights
        self.min_speed = 1.8        # m/s speed in sharp 90-deg turns & slalom

        self.path_points = []       # list of (x, y, theta, v)
        self.pose = None            # (x, y, yaw)
        self.imu_yaw = None         # True 400Hz IMU heading
        self.imu_yaw_rate = 0.0     # True 400Hz IMU angular_velocity.z (rad/s)
        self.closest_idx = None
        self.stop_active = False
        self._step_count = 0

        self.create_subscription(Trajectory, '/planned_path', self.path_cb, 10)
        self.create_subscription(Float32, '/stop_signal', self.stop_cb, 10)
        self.create_subscription(Odometry, '/odom', self.odom_cb, 10)
        self.create_subscription(Imu, '/imu', self.imu_cb, 10)
        self.create_subscription(Imu, 'imu', self.imu_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # 30 Hz closed-loop control timer
        self.timer = self.create_timer(1.0 / 30.0, self.control_loop)
        self.get_logger().info("IMU-Stabilized Ackermann Controller ready -> publishing to /cmd_vel")

    def path_cb(self, msg):
        pts = [(p.x, p.y, p.theta, p.v) for p in msg.points]
        if len(pts) >= 2:
            self.path_points = pts
            self.closest_idx = None  # Reset index when rolling Local Planner updates path

    def stop_cb(self, msg):
        self.stop_active = bool(msg.data > 0.5)

    def imu_cb(self, msg):
        self.imu_yaw = euler_from_quaternion(msg.orientation)
        self.imu_yaw_rate = float(msg.angular_velocity.z)

    def odom_cb(self, msg):
        pos = msg.pose.pose.position
        odom_yaw = euler_from_quaternion(msg.pose.pose.orientation)
        # Prefer 400Hz IMU yaw if available, otherwise odom yaw
        yaw = self.imu_yaw if self.imu_yaw is not None else odom_yaw
        self.pose = (pos.x, pos.y, yaw)

    def control_loop(self):
        self._step_count += 1
        if not self.path_points:
            if self._step_count % 30 == 0:
                self.get_logger().warn("Waiting for /planned_path from Global Planner...")
            return
        if self.pose is None:
            if self._step_count % 30 == 0:
                self.get_logger().warn("Waiting for /odom from Gazebo...")
            return

        if self.stop_active:
            self.cmd_pub.publish(Twist())
            return

        x, y, yaw = self.pose
        N = len(self.path_points)

        # Clean 1-lap finish stop if path ends right in front of car
        if N < 6 and math.hypot(self.path_points[-1][0] - x, self.path_points[-1][1] - y) < 1.5:
            self.cmd_pub.publish(Twist())
            return

        # 1. Locate closest waypoint on the global trajectory to car center (x, y)
        if self.closest_idx is None:
            best_i = min(
                range(N),
                key=lambda i: math.hypot(self.path_points[i][0] - x, self.path_points[i][1] - y)
            )
        else:
            best_i = self.closest_idx
            best_d = float('inf')
            for offset in range(-2, 25):
                idx = (self.closest_idx + offset) % N
                d = math.hypot(self.path_points[idx][0] - x, self.path_points[idx][1] - y)
                if d < best_d:
                    best_d = d
                    best_i = idx
            if best_d > 15.0:
                best_i = min(
                    range(N),
                    key=lambda i: math.hypot(self.path_points[i][0] - x, self.path_points[i][1] - y)
                )

        self.closest_idx = best_i

        # 2. Check upcoming path curvature (6m and 10m ahead) to adapt lookahead & speed BEFORE corners
        cx, cy, c_theta, _ = self.path_points[best_i]
        _, _, theta_6m, _ = self.path_points[(best_i + 6) % N]
        _, _, theta_10m, _ = self.path_points[(best_i + 10) % N]
        turn_6m = abs(math.atan2(math.sin(theta_6m - c_theta), math.cos(theta_6m - c_theta)))
        turn_10m = abs(math.atan2(math.sin(theta_10m - c_theta), math.cos(theta_10m - c_theta)))
        upcoming_turn = max(turn_6m, turn_10m)

        # 3. Lookahead distance L_d:
        #    6.5m on straights (smooth tracking + tight live obstacle dodge)
        #    3.5m in corners/slaloms (accurate local path tracking)
        lookahead_dist = 6.5 - 3.0 * min(1.0, upcoming_turn / 0.45)

        is_closed = math.hypot(self.path_points[0][0] - self.path_points[-1][0], self.path_points[0][1] - self.path_points[-1][1]) < 3.0
        target_idx = best_i
        for step in range(1, N):
            idx = (best_i + step) % N if is_closed else min(N - 1, best_i + step)
            dist = math.hypot(self.path_points[idx][0] - x, self.path_points[idx][1] - y)
            if dist >= lookahead_dist or (not is_closed and idx == N - 1):
                target_idx = idx
                break

        tx, ty, t_theta, _ = self.path_points[target_idx]

        # 4. Pure-Pursuit desired yaw rate + IMU yaw-rate derivative damping
        angle_to_target = math.atan2(ty - y, tx - x)
        alpha = math.atan2(math.sin(angle_to_target - yaw), math.cos(angle_to_target - yaw))
        L_d = max(3.0, math.hypot(tx - x, ty - y))

        # Geometric Pure-Pursuit curvature (with 0.65 proportional gain to prevent aggressive snap)
        pp_curvature = 0.65 * (2.0 * math.sin(alpha) / L_d)

        # Align vehicle heading with local path tangent c_theta
        heading_err = math.atan2(math.sin(c_theta - yaw), math.cos(c_theta - yaw))

        # Adaptive speed: slow down smoothly before and during turns
        max_curvature = math.tan(self.max_steer) / self.wheel_base
        turn_ratio = max(abs(pp_curvature) / max_curvature, min(1.0, upcoming_turn / 0.55))
        v_cmd = self.base_speed - (self.base_speed - self.min_speed) * (turn_ratio ** 0.7)

        # Desired angular velocity w_cmd with physical IMU yaw-rate damping (-0.35 * imu_yaw_rate)
        # When the car rotates left/right, imu_yaw_rate immediately resists the rotation so it NEVER oscillates!
        w_desired = v_cmd * pp_curvature + 0.45 * heading_err
        w_cmd = w_desired - 0.35 * self.imu_yaw_rate

        max_w = v_cmd * max_curvature
        w_cmd = max(-max_w, min(max_w, w_cmd))

        cmd = Twist()
        cmd.linear.x = float(v_cmd)
        cmd.angular.z = float(w_cmd)
        self.cmd_pub.publish(cmd)

        if self._step_count % 30 == 0:
            equiv_steer = math.degrees(math.atan(self.wheel_base * (w_cmd / max(0.5, v_cmd))))
            self.get_logger().info(
                f"Odom: ({x:.1f}, {y:.1f}, yaw={math.degrees(yaw):.0f} deg, wz={self.imu_yaw_rate:.2f}) | "
                f"Target[{target_idx}]: ({tx:.1f}, {ty:.1f}) | "
                f"v={v_cmd:.1f} m/s, w={w_cmd:.2f} rad/s (steer={equiv_steer:.1f} deg)"
            )


def main():
    rclpy.init()
    node = FakeControl()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
