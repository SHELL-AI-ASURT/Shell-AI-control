#!/usr/bin/env python3
"""
Lightweight 2027 Urban Concept Ackermann Car Simulator for RViz Testing
=======================================================================
Drives a kinematic bicycle-model vehicle along /planned_path directly in RViz
(no Gazebo, no Docker, no external Control dependency) so you can rapidly test
Global + Local Planner live obstacle avoidance.

Publishes:
  - /odom        (nav_msgs/Odometry)
  - /tf          (map -> base_link)
  - /car_marker  (visualization_msgs/MarkerArray: 3D car body + driven trail)
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Quaternion, TransformStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from shell_interfaces.msg import ObstacleArray, Trajectory


class RvizCarSim(Node):
    def __init__(self):
        super().__init__('rviz_car_sim')

        self.declare_parameter('x0', 0.0)
        self.declare_parameter('y0', -0.5)
        self.declare_parameter('yaw0', 0.0)
        self.declare_parameter('wheelbase', 1.80)
        self.declare_parameter('vehicle_width', 1.25)
        self.declare_parameter('vehicle_length', 2.40)
        self.declare_parameter('max_steer_rad', 0.35)
        self.declare_parameter('lookahead', 3.5)
        self.declare_parameter('rate_hz', 20.0)

        self.x = float(self.get_parameter('x0').value)
        self.y = float(self.get_parameter('y0').value)
        self.yaw = float(self.get_parameter('yaw0').value)
        self.v = 0.0
        self.wb = float(self.get_parameter('wheelbase').value)
        self.veh_w = float(self.get_parameter('vehicle_width').value)
        self.veh_l = float(self.get_parameter('vehicle_length').value)
        self.max_steer = float(self.get_parameter('max_steer_rad').value)
        self.lookahead = float(self.get_parameter('lookahead').value)
        self.dt = 1.0 / max(1.0, float(self.get_parameter('rate_hz').value))

        self.path = None          # np.ndarray (N, 4) [x, y, theta, v]
        self.obstacles = []       # list of (ox, oy, r)
        self.stop_active = False
        self.trail = []
        self.min_obs_clear = 1e9
        self.collided = False
        self.done_logged = False
        self._step_i = 0

        self.create_subscription(Trajectory, '/planned_path', self.path_cb, 10)
        self.create_subscription(Float32, '/stop_signal', self.stop_cb, 10)
        self.create_subscription(ObstacleArray, '/obstacles', self.obs_cb, 10)

        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/car_marker', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self.create_timer(self.dt, self.step)
        self.get_logger().info(
            f"RViz Ackermann Car Sim ready at ({self.x:.2f}, {self.y:.2f}) — waiting for /planned_path..."
        )

    def path_cb(self, msg: Trajectory):
        if len(msg.points) < 2:
            return
        self.path = np.array([(p.x, p.y, p.theta, p.v) for p in msg.points], dtype=float)

    def stop_cb(self, msg: Float32):
        self.stop_active = bool(msg.data > 0.5)

    def obs_cb(self, msg: ObstacleArray):
        self.obstacles = [
            (float(o.center.x), float(o.center.y), max(0.45, float(getattr(o, 'radius', 0.45))))
            for o in msg.obstacles
        ]

    def step(self):
        if self.path is not None and len(self.path) >= 2:
            dists = np.hypot(self.path[:, 0] - self.x, self.path[:, 1] - self.y)
            nearest = int(np.argmin(dists))
            dist_to_end = math.hypot(self.path[-1, 0] - self.x, self.path[-1, 1] - self.y)
            at_lap_finish = dist_to_end < 1.5 and (len(self.path) < 10 or nearest >= len(self.path) - 12)
            if self.stop_active or at_lap_finish:
                # Smooth braking to 0
                self.v = max(0.0, self.v - 3.0 * self.dt)
                if not self.done_logged and (at_lap_finish or self.v < 0.05) and self.v < 0.05:
                    self.done_logged = True
                    verdict = "COLLISION" if self.collided else "NO COLLISION"
                    self.get_logger().info(
                        f"Finished lap! Verdict: {verdict} | Min obstacle clearance = {self.min_obs_clear:.2f} m"
                    )
            else:
                # Walk forward along path to lookahead distance
                tgt_idx = nearest
                for k in range(nearest, len(self.path)):
                    if dists[k] >= self.lookahead:
                        tgt_idx = k
                        break
                    tgt_idx = k
                tx, ty = float(self.path[tgt_idx, 0]), float(self.path[tgt_idx, 1])
                v_tgt = float(self.path[min(nearest + 2, len(self.path) - 1), 3])

                dx, dy = tx - self.x, ty - self.y
                local_y = -dx * math.sin(self.yaw) + dy * math.cos(self.yaw)
                steer = math.atan2(2.0 * self.wb * local_y, dx * dx + dy * dy + 1e-6)
                steer = max(-self.max_steer, min(self.max_steer, steer))

                # Longitudinal accel/decel clamp
                dv = np.clip(v_tgt - self.v, -2.5 * self.dt, 1.5 * self.dt)
                self.v = max(0.0, self.v + float(dv))

                # Ackermann bicycle kinematics
                if self.v > 0.01:
                    self.yaw += (self.v / self.wb) * math.tan(steer) * self.dt
                    self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))
                    self.x += self.v * math.cos(self.yaw) * self.dt
                    self.y += self.v * math.sin(self.yaw) * self.dt

            # 3-circle physical clearance check against obstacles
            if self.obstacles:
                r_c = 0.5 * self.veh_w + 0.10
                for off in (-0.05, 0.85, 1.75):
                    cx = self.x + math.cos(self.yaw) * off
                    cy = self.y + math.sin(self.yaw) * off
                    for ox, oy, orad in self.obstacles:
                        clr = math.hypot(cx - ox, cy - oy) - (r_c + orad)
                        if clr < self.min_obs_clear:
                            self.min_obs_clear = clr
                        if clr < 0.0 and not self.collided:
                            self.collided = True
                            self.get_logger().error(
                                f"COLLISION at ({self.x:.1f}, {self.y:.1f})! clearance={clr:.2f} m"
                            )

        if self._step_i % 3 == 0:
            self.trail.append((self.x, self.y))
            if len(self.trail) > 2000:
                self.trail = self.trail[-2000:]
        self._step_i += 1

        self._publish_all()

    def _publish_all(self):
        now = self.get_clock().now().to_msg()
        q = Quaternion(x=0.0, y=0.0, z=math.sin(0.5 * self.yaw), w=math.cos(0.5 * self.yaw))

        # 1. TF (map -> base_link)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = now
        tf_msg.header.frame_id = 'map'
        tf_msg.child_frame_id = 'base_link'
        tf_msg.transform.translation.x = self.x
        tf_msg.transform.translation.y = self.y
        tf_msg.transform.rotation = q
        self.tf_broadcaster.sendTransform(tf_msg)

        # 2. /odom
        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = 'map'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation = q
        odom.twist.twist.linear.x = self.v
        self.odom_pub.publish(odom)

        # 3. RViz Car Marker + Driven Trail
        ma = MarkerArray()
        car = Marker()
        car.header.stamp = now
        car.header.frame_id = 'map'
        car.ns = 'car'
        car.id = 0
        car.type = Marker.CUBE
        car.action = Marker.ADD
        # Shift box center forward from rear axle (base_link)
        center_shift = 0.5 * self.veh_l - 0.35
        car.pose.position.x = self.x + math.cos(self.yaw) * center_shift
        car.pose.position.y = self.y + math.sin(self.yaw) * center_shift
        car.pose.position.z = 0.4
        car.pose.orientation = q
        car.scale.x = self.veh_l
        car.scale.y = self.veh_w
        car.scale.z = 0.8
        if self.collided:
            car.color.r, car.color.g, car.color.b, car.color.a = 1.0, 0.1, 0.1, 0.95
        else:
            car.color.r, car.color.g, car.color.b, car.color.a = 0.15, 0.65, 1.0, 0.95
        ma.markers.append(car)

        if len(self.trail) >= 2:
            tr = Marker()
            tr.header.stamp = now
            tr.header.frame_id = 'map'
            tr.ns = 'trail'
            tr.id = 1
            tr.type = Marker.LINE_STRIP
            tr.action = Marker.ADD
            tr.scale.x = 0.14
            tr.color.r, tr.color.g, tr.color.b, tr.color.a = 1.0, 0.9, 0.1, 0.85
            for px, py in self.trail:
                tr.points.append(Point(x=float(px), y=float(py), z=0.04))
            ma.markers.append(tr)

        self.marker_pub.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = RvizCarSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
