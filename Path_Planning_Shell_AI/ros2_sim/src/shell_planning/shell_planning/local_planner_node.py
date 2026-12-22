#!/usr/bin/env python3
"""
ROS 2 Local Planner Node (Rolling-Horizon Frenet Optimal Trajectory + Behavioral FSM)
=====================================================================================
Subscribes:
  - /global_path        (nav_msgs/Path)               Master reference line from Global Planner
  - /odom               (nav_msgs/Odometry)           Vehicle pose & speed from SLAM / Gazebo
  - /local_costmap      (nav_msgs/OccupancyGrid)      Live obstacle grid from SLAM
  - /obstacles          (shell_interfaces/ObstacleArray) Live detected obstacles from Perception
  - /left_boundary      (shell_interfaces/Boundary)   Optional left track wall
  - /right_boundary     (shell_interfaces/Boundary)   Optional right track wall
  - /emergency_pullover (std_msgs/Bool)               Optional fault pullover trigger (Art. 18c)

Publishes:
  - /path                  (nav_msgs/Path)            Collision-free stitched path for Control
  - /planned_path          (shell_interfaces/Trajectory) Velocity-profiled trajectory
  - /stop_signal           (std_msgs/Float32)         1.0 on E-Stop / Stop-and-Go, 0.0 otherwise
  - /local_planner/state   (std_msgs/String)          JSON FSM state + Art. 50/17b vehicle signals
  - /local_planner/debug   (visualization_msgs/MarkerArray) Candidate lattice & 3-circle footprint
"""

import json
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import Bool, Float32, String
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from geometry_msgs.msg import PoseStamped, Quaternion, Point as RosPoint
from visualization_msgs.msg import Marker, MarkerArray

try:
    from tf2_ros import Buffer, TransformException, TransformListener
    TF2_AVAILABLE = True
except ImportError:
    TF2_AVAILABLE = False

try:
    from shell_interfaces.msg import Trajectory, TrajectoryPoint, Boundary, ObstacleArray
    SHELL_MSGS = True
except ImportError:
    SHELL_MSGS = False

from shell_planning.local_planner_core import (
    Costmap2D,
    LocalPlannerCore,
    LocalPlannerParams,
    ObstacleTracker,
    PlannerState,
)


def euler_from_quaternion(q) -> float:
    t0 = +2.0 * (q.w * q.z + q.x * q.y)
    t1 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(t0, t1)


def quaternion_from_euler(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(0.5 * yaw)
    q.w = math.cos(0.5 * yaw)
    return q


class LocalPlannerNode(Node):
    def __init__(self):
        super().__init__('local_planner_node')

        # --- Declare 2027 Rule-Compliant Parameters ---
        d = LocalPlannerParams()
        self.declare_parameter('vehicle_width', d.vehicle_width)
        self.declare_parameter('vehicle_length', d.vehicle_length)
        self.declare_parameter('wheelbase', d.wheelbase)
        self.declare_parameter('rear_overhang', d.rear_overhang)
        self.declare_parameter('mirror_margin', d.mirror_margin)
        self.declare_parameter('min_turning_radius', d.min_turning_radius)
        self.declare_parameter('safety_margin', d.safety_margin)
        self.declare_parameter('min_emergency_margin', d.min_emergency_margin)
        self.declare_parameter('wall_margin', d.wall_margin)
        self.declare_parameter('horizon_length', d.horizon_length)
        self.declare_parameter('sensor_range_m', d.sensor_range_m)
        self.declare_parameter('v_max', d.v_max)
        self.declare_parameter('v_min', d.v_min)
        self.declare_parameter('a_lat_max', d.a_lat_max)
        self.declare_parameter('wet_weather', d.wet_weather)
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('publish_debug', True)
        self.declare_parameter('use_obstacle_tracker', True)
        self.declare_parameter('obstacle_confirm_hits', 2)
        self.declare_parameter('obstacle_hold_sec', 1.35)
        self.declare_parameter('local_only', False)
        self.declare_parameter('publish_stop_signal', False)

        prm = LocalPlannerParams(
            vehicle_width=float(self.get_parameter('vehicle_width').value),
            vehicle_length=float(self.get_parameter('vehicle_length').value),
            wheelbase=float(self.get_parameter('wheelbase').value),
            rear_overhang=float(self.get_parameter('rear_overhang').value),
            mirror_margin=float(self.get_parameter('mirror_margin').value),
            min_turning_radius=float(self.get_parameter('min_turning_radius').value),
            safety_margin=float(self.get_parameter('safety_margin').value),
            min_emergency_margin=float(self.get_parameter('min_emergency_margin').value),
            wall_margin=float(self.get_parameter('wall_margin').value),
            horizon_length=float(self.get_parameter('horizon_length').value),
            sensor_range_m=float(self.get_parameter('sensor_range_m').value),
            v_max=float(self.get_parameter('v_max').value),
            v_min=float(self.get_parameter('v_min').value),
            a_lat_max=float(self.get_parameter('a_lat_max').value),
            wet_weather=bool(self.get_parameter('wet_weather').value),
        )
        self.frame_id = str(self.get_parameter('frame_id').value)
        self.publish_debug = bool(self.get_parameter('publish_debug').value)
        self.use_obstacle_tracker = bool(self.get_parameter('use_obstacle_tracker').value)
        self.local_only = bool(self.get_parameter('local_only').value)
        self.publish_stop_signal = bool(self.get_parameter('publish_stop_signal').value)
        self.core = LocalPlannerCore(prm)
        self.obs_tracker = ObstacleTracker(
            confirm_hits=int(self.get_parameter('obstacle_confirm_hits').value),
            hold_sec=float(self.get_parameter('obstacle_hold_sec').value),
            default_radius=prm.default_obstacle_radius,
        )

        # --- State ---
        self.pose = None          # (x, y, yaw)
        self._odom_xy = None      # (x, y)
        self._odom_raw_yaw = 0.0
        self._odom_frames = None  # (header.frame_id, child_frame_id)
        self._tf_yaw_logged = False
        self.speed = 0.0
        self.obstacles = []       # list of (x, y, r)
        self.costmap = None       # Costmap2D
        self.left_pts = None
        self.right_pts = None
        self.global_xy = None
        self.pullover_requested = False
        self._last_stop_sent = False
        self._last_pub_arr = None
        self._last_pub_sec = -1e9
        self._tick_count = 0

        # TF2 listener: Ignition Gazebo's ros_gz_bridge OdometryWithCovariance leaves
        # /odom pose.orientation stuck at yaw=0, whereas /tf (odom -> base_link) has true yaw!
        if TF2_AVAILABLE:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
        else:
            self.tf_buffer = None
            self.tf_listener = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # --- Subscribers ---
        self.create_subscription(Path, '/global_path', self.global_path_cb, qos)
        self.create_subscription(Odometry, '/odom', self.odom_cb, qos)
        self.create_subscription(OccupancyGrid, '/local_costmap', self.costmap_cb, qos)
        self.create_subscription(Bool, '/emergency_pullover', self.pullover_cb, qos)
        if SHELL_MSGS:
            self.create_subscription(ObstacleArray, '/obstacles', self.obs_cb, qos)
            self.create_subscription(Boundary, '/left_boundary', self.left_cb, qos)
            self.create_subscription(Boundary, '/right_boundary', self.right_cb, qos)

        # --- Publishers ---
        self.path_pub = self.create_publisher(Path, '/path', qos)
        self.stop_pub = (
            self.create_publisher(Float32, '/stop_signal', qos)
            if self.publish_stop_signal
            else None
        )
        self.state_pub = self.create_publisher(String, '/local_planner/state', qos)
        self.debug_pub = self.create_publisher(MarkerArray, '/local_planner/debug', qos)
        self.traj_pub = self.create_publisher(Trajectory, '/planned_path', qos) if SHELL_MSGS else None

        rate_hz = max(1.0, float(self.get_parameter('rate_hz').value))
        self.create_timer(1.0 / rate_hz, self.control_tick)
        self.get_logger().info(
            f"Local Planner (2027 FOT) Ready @ {rate_hz:.0f} Hz | "
            f"W={prm.vehicle_width}m L={prm.vehicle_length}m R_min={prm.min_turning_radius}m "
            f"wet={prm.wet_weather} stop_pub={self.publish_stop_signal}"
        )

    # ------------------------------------------------------------------ Callbacks
    def global_path_cb(self, msg: Path):
        if len(msg.poses) < 2:
            return
        pts = np.array([(p.pose.position.x, p.pose.position.y) for p in msg.poses], dtype=float)
        if self.global_xy is not None and len(pts) == len(self.global_xy) and np.allclose(pts, self.global_xy, atol=1e-2):
            return
        self.global_xy = pts
        self._rebuild_reference()

    def left_cb(self, msg):
        pts = np.array([(p.x, p.y) for p in msg.points], dtype=float)
        if len(pts) < 2:
            return
        if self.left_pts is not None and len(pts) == len(self.left_pts) and np.allclose(pts, self.left_pts, atol=1e-2):
            return
        self.left_pts = pts
        if self.global_xy is not None:
            self._rebuild_reference()

    def right_cb(self, msg):
        pts = np.array([(p.x, p.y) for p in msg.points], dtype=float)
        if len(pts) < 2:
            return
        if self.right_pts is not None and len(pts) == len(self.right_pts) and np.allclose(pts, self.right_pts, atol=1e-2):
            return
        self.right_pts = pts
        if self.global_xy is not None:
            self._rebuild_reference()

    def _rebuild_reference(self):
        try:
            self.core.set_global_path(self.global_xy, self.left_pts, self.right_pts)
            self.get_logger().info(
                f"Loaded /global_path ({len(self.global_xy)} pts, "
                f"length={self.core.ref.total_length:.1f} m)"
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to build Frenet reference: {exc}")

    def _resolve_yaw(self) -> float:
        """
        Resolve true vehicle yaw: prefer TF (odom -> base_link) when available
        (fixes Ignition Gazebo ros_gz_bridge /odom orientation stuck at yaw=0),
        falling back cleanly to /odom orientation in standalone RViz / SLAM setups
        where TF is not published.
        """
        if self.tf_buffer is not None and self._odom_frames is not None:
            parent_frame, child_frame = self._odom_frames
            parent_frame = parent_frame.lstrip('/')
            child_frame = child_frame.lstrip('/')
            if parent_frame and child_frame:
                try:
                    tf_msg = self.tf_buffer.lookup_transform(
                        parent_frame, child_frame, Time()
                    )
                    if not self._tf_yaw_logged:
                        self._tf_yaw_logged = True
                        self.get_logger().info(
                            f"Using TF heading ({parent_frame} -> {child_frame}) for true vehicle yaw"
                        )
                    return euler_from_quaternion(tf_msg.transform.rotation)
                except TransformException:
                    pass
        return self._odom_raw_yaw

    def odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        self._odom_xy = (float(p.x), float(p.y))
        self._odom_raw_yaw = euler_from_quaternion(msg.pose.pose.orientation)
        if msg.header.frame_id and msg.child_frame_id:
            self._odom_frames = (str(msg.header.frame_id), str(msg.child_frame_id))
        yaw = self._resolve_yaw()
        self.pose = (float(p.x), float(p.y), float(yaw))
        self.speed = float(msg.twist.twist.linear.x)

    def obs_cb(self, msg):
        raw_obs = [
            (float(o.center.x), float(o.center.y), float(getattr(o, 'radius', 0.45)))
            for o in msg.obstacles
        ]
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if self.use_obstacle_tracker:
            self.obstacles = self.obs_tracker.update(raw_obs, now_sec)
        else:
            self.obstacles = raw_obs

    def costmap_cb(self, msg: OccupancyGrid):
        h = int(msg.info.height)
        w = int(msg.info.width)
        if h <= 0 or w <= 0 or len(msg.data) != h * w:
            return
        grid = np.array(msg.data, dtype=np.int8).reshape((h, w))
        origin_yaw = euler_from_quaternion(msg.info.origin.orientation)
        self.costmap = Costmap2D(
            data=grid,
            resolution=float(msg.info.resolution),
            origin_x=float(msg.info.origin.position.x),
            origin_y=float(msg.info.origin.position.y),
            origin_yaw=origin_yaw,
        )

    def pullover_cb(self, msg: Bool):
        self.pullover_requested = bool(msg.data)

    # ------------------------------------------------------------------ Main Loop
    def control_tick(self):
        if self.pose is None or self._odom_xy is None:
            return
        # Refresh yaw from latest TF transform every 20 Hz tick
        self.pose = (self._odom_xy[0], self._odom_xy[1], float(self._resolve_yaw()))

        # Standalone Local-Only Mode (ZERO Global Planner, ZERO prior map):
        # Extract rolling ~27m local centerline live from visible left & right boundaries!
        if self.local_only or self.global_xy is None:
            if self.left_pts is None or self.right_pts is None:
                return
            try:
                self.core.update_from_live_boundaries(self.pose, self.left_pts, self.right_pts)
            except Exception as exc:
                self.get_logger().warn(f"Waiting for valid visible boundaries: {exc}", throttle_duration_sec=2.0)
                return

        if self.core.ref is None:
            return

        now_sec = self.get_clock().now().nanoseconds * 1e-9
        active_obs = self.obs_tracker.get_confirmed(now_sec) if self.use_obstacle_tracker else self.obstacles
        res = self.core.plan(
            car_pose=self.pose,
            car_speed=self.speed,
            obstacles=active_obs,
            costmap=self.costmap,
            now_sec=now_sec,
            pullover_requested=self.pullover_requested,
        )
        if res is None:
            return

        stamp = self.get_clock().now().to_msg()
        out_arr = res.stitched_xyyawv
        # If Perception owns emergency braking (publish_stop_signal=False), never publish a 2.5m
        # stub path that could falsely trip Control's finish-line stop — instead publish the
        # candidate with maximum obstacle clearance so Control keeps steering away.
        if (
            not self.publish_stop_signal
            and res.state == PlannerState.EMERGENCY_STOP
            and res.selected is None
            and res.candidates
        ):
            best_escape = max(res.candidates, key=lambda c: c.min_clearance)
            v_esc = np.full_like(best_escape.x, self.core.prm.v_min)
            out_arr = np.column_stack([best_escape.x, best_escape.y, best_escape.yaw, v_esc])

        # Publish immediately when spliced path changes, or every 1.0s as a steady heartbeat
        # (prevents 20 Hz array churn in external velocity_profile / pure_node during CRUISE!)
        path_changed = (
            self._last_pub_arr is None
            or self._last_pub_arr.shape != out_arr.shape
            or not np.array_equal(self._last_pub_arr, out_arr)
        )
        if path_changed or (now_sec - self._last_pub_sec) >= 1.0:
            self._publish_path(out_arr, stamp)
            self._last_pub_arr = out_arr.copy()
            self._last_pub_sec = now_sec

        # /stop_signal is disabled by default so Perception has sole ownership of emergency braking
        if self.stop_pub is not None:
            if res.stop_signal:
                self.stop_pub.publish(Float32(data=1.0))
                self._last_stop_sent = True
            elif self._last_stop_sent:
                self.stop_pub.publish(Float32(data=0.0))
                self._last_stop_sent = False

        # Publish FSM state + Art. 50/17b vehicle signal hooks
        state_payload = {
            'state': res.state.value,
            'car_s': round(res.car_s, 2),
            'car_d': round(res.car_d, 2),
            'solve_ms': round(res.solve_time_ms, 2),
            'tier2': res.used_tier2_relaxation,
            'signals': {
                'turn_left': res.signals.turn_left,
                'turn_right': res.signals.turn_right,
                'brake_light': res.signals.brake_light,
                'hazard_lights': res.signals.hazard_lights,
                'horn': res.signals.horn,
            },
        }
        self.state_pub.publish(String(data=json.dumps(state_payload)))

        if self.publish_debug and (self._tick_count % 2 == 0):
            self._publish_debug_markers(res, stamp)

        self._tick_count += 1
        if self._tick_count % 20 == 0 or res.state == PlannerState.EMERGENCY_STOP:
            self.get_logger().info(
                f"[{res.state.value}] s={res.car_s:.1f}m d={res.car_d:+.2f}m "
                f"yaw={math.degrees(self.pose[2]):+.1f}deg solve={res.solve_time_ms:.1f}ms "
                f"tier2={res.used_tier2_relaxation}"
            )

    def _publish_path(self, arr: np.ndarray, stamp):
        ros_path = Path()
        ros_path.header.frame_id = self.frame_id
        ros_path.header.stamp = stamp

        traj = Trajectory() if self.traj_pub is not None else None
        for x, y, yaw, v in arr:
            ps = PoseStamped()
            ps.header = ros_path.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation = quaternion_from_euler(float(yaw))
            ros_path.poses.append(ps)

            if traj is not None:
                tp = TrajectoryPoint()
                tp.x = float(x)
                tp.y = float(y)
                tp.theta = float(yaw)
                tp.v = float(round(v, 2))
                traj.points.append(tp)

        self.path_pub.publish(ros_path)
        if traj is not None:
            self.traj_pub.publish(traj)

    def _publish_debug_markers(self, res, stamp):
        ma = MarkerArray()

        # Clear previous markers cleanly
        clear_m = Marker()
        clear_m.header.frame_id = self.frame_id
        clear_m.header.stamp = stamp
        clear_m.action = Marker.DELETEALL
        ma.markers.append(clear_m)

        # Draw candidate trajectories (subsampled to keep RViz lightweight)
        mid = 1
        for cand in res.candidates[::2]:
            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = stamp
            m.ns = 'candidates'
            m.id = mid
            mid += 1
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.05
            if cand.feasible:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.6, 0.8, 1.0, 0.35
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 0.25
            for px, py in zip(cand.x[::2], cand.y[::2]):
                m.points.append(RosPoint(x=float(px), y=float(py), z=0.05))
            ma.markers.append(m)

        # Highlight selected trajectory in bright cyan
        if res.selected is not None:
            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = stamp
            m.ns = 'selected_local'
            m.id = 0
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.18
            m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 1.0, 0.9, 1.0
            for px, py in zip(res.selected.x, res.selected.y):
                m.points.append(RosPoint(x=float(px), y=float(py), z=0.12))
            ma.markers.append(m)

        # In Local-Only Mode, draw the live extracted local centerline (white) + cropped visible walls (orange)
        if self.core.local_only_mode and self.core.ref is not None:
            cl_m = Marker()
            cl_m.header.frame_id = self.frame_id
            cl_m.header.stamp = stamp
            cl_m.ns = 'live_centerline'
            cl_m.id = 0
            cl_m.type = Marker.LINE_STRIP
            cl_m.action = Marker.ADD
            cl_m.scale.x = 0.09
            cl_m.color.r, cl_m.color.g, cl_m.color.b, cl_m.color.a = 1.0, 1.0, 1.0, 0.75
            for px, py in self.core.ref.xy:
                cl_m.points.append(RosPoint(x=float(px), y=float(py), z=0.08))
            ma.markers.append(cl_m)

            for wid, wpts in enumerate((self.core.vis_left, self.core.vis_right)):
                if wpts is None or len(wpts) < 2:
                    continue
                wm = Marker()
                wm.header.frame_id = self.frame_id
                wm.header.stamp = stamp
                wm.ns = 'visible_walls'
                wm.id = wid
                wm.type = Marker.LINE_STRIP
                wm.action = Marker.ADD
                wm.scale.x = 0.32
                wm.color.r, wm.color.g, wm.color.b, wm.color.a = 1.0, 0.55, 0.0, 0.95
                for px, py in wpts:
                    wm.points.append(RosPoint(x=float(px), y=float(py), z=0.06))
                ma.markers.append(wm)

        # Draw 3-circle vehicle footprint at current car pose
        if self.pose is not None:
            cx0, cy0, yaw0 = self.pose
            r_c = self.core.prm.circle_radius
            for k, off in enumerate(self.core.prm.circle_offsets):
                cm = Marker()
                cm.header.frame_id = self.frame_id
                cm.header.stamp = stamp
                cm.ns = 'footprint_3circle'
                cm.id = k
                cm.type = Marker.CYLINDER
                cm.action = Marker.ADD
                cm.pose.position.x = cx0 + math.cos(yaw0) * float(off)
                cm.pose.position.y = cy0 + math.sin(yaw0) * float(off)
                cm.pose.position.z = 0.1
                cm.scale.x = 2.0 * r_c
                cm.scale.y = 2.0 * r_c
                cm.scale.z = 0.05
                cm.color.r, cm.color.g, cm.color.b, cm.color.a = 1.0, 0.85, 0.0, 0.35
                ma.markers.append(cm)

            # Draw live perception sensor-range ring around car (e.g., 25 m LiDAR bubble)
            sr = Marker()
            sr.header.frame_id = self.frame_id
            sr.header.stamp = stamp
            sr.ns = 'sensor_range'
            sr.id = 0
            sr.type = Marker.LINE_STRIP
            sr.action = Marker.ADD
            sr.scale.x = 0.08
            sr.color.r, sr.color.g, sr.color.b, sr.color.a = 0.2, 0.9, 1.0, 0.35
            rad_s = self.core.prm.sensor_range_m
            for ang in np.linspace(0.0, 2.0 * math.pi, 49):
                sr.points.append(RosPoint(
                    x=cx0 + rad_s * math.cos(float(ang)),
                    y=cy0 + rad_s * math.sin(float(ang)),
                    z=0.03,
                ))
            ma.markers.append(sr)

        self.debug_pub.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
