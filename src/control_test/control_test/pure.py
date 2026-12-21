import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
    DurabilityPolicy
)

import math
import numpy as np

from std_msgs.msg import Float32
from nav_msgs.msg import Odometry, Path

from tf2_ros import Buffer, TransformException, TransformListener


# ==============================================================================
# TUNABLE PARAMETERS
# ==============================================================================

WHEELBASE = 1.8
MAX_STEER_DEG = 20.0
GAZEBO_REAR_AXLE_OFFSET = 0.805  # m behind the odometry origin
GAZEBO_LOOKAHEAD_TIME = 8.5  #4.0/3.0  # s
GAZEBO_LOOKAHEAD_MIN = 9    # m      #3.5
GAZEBO_LOOKAHEAD_MAX = 9.5    # m       #5.5
GAZEBO_CURVE_PREVIEW = 6.0   # m       #6.0
GAZEBO_TIGHT_CURVATURE = 0.08  # 1/m  #0.08

K_LD = 0.7
LD_MIN = 1.6
LD_MAX = 5.8

# ==============================================================================


class SprintPurePursuitNode(Node):

    def __init__(self):

        super().__init__('pure_node')

        # --------------------------------------------------
        # Vehicle State
        # --------------------------------------------------

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.v = 0.0

        # Target velocity received from Velocity Profiler
        self.target_v = 0.0
        self.target_velocity_received = False

        # --------------------------------------------------
        # Path Data
        # --------------------------------------------------

        self.waypoints = []
        self.last_idx = 0

        self.path_xy = np.empty((0, 2))
        self.path_distances = np.empty(0)
        self.path_curvature = np.empty(0)

        # --------------------------------------------------
        # Gazebo Configuration
        # --------------------------------------------------

        self.use_gazebo = self.declare_parameter(
            'use_gazebo', False
        ).value

        if self.use_gazebo:

            self.odom_frames = None

            self.tf_buffer = Buffer()

            self.tf_listener = TransformListener(
                self.tf_buffer,
                self
            )

        # --------------------------------------------------
        # QoS Configuration
        # --------------------------------------------------

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.VOLATILE
        )

        # --------------------------------------------------
        # Publishers
        # --------------------------------------------------

        self.steer_pub = self.create_publisher(
            Float32,
            '/steer',
            qos
        )

        # --------------------------------------------------
        # Subscribers
        # --------------------------------------------------

        self.create_subscription(
            Odometry,
            '/state',
            self.state_cb,
            qos
        )

        self.create_subscription(
            Path,
            '/path',
            self.path_cb,
            qos
        )

        # Receive target velocity from Velocity Profiler
        self.create_subscription(
            Float32,
            '/target_velocity',
            self.target_velocity_cb,
            qos
        )

        self.create_subscription(
            Float32,
            '/stop_signal',
            self.stop_cb,
            qos
        )

        # --------------------------------------------------
        # Control Timer
        # --------------------------------------------------

        self.stop_signal = False

        self.create_timer(
            0.1,
            self.control_loop
        )

        self.get_logger().info(
            "Pure Pursuit Node Started"
        )

        self.get_logger().info(
            "Waiting for Path, Odometry and Target Velocity..."
        )
        self.get_logger().info(
            f"GAZEBO LOOKAHEAD SETTINGS: "
            f"TIME={GAZEBO_LOOKAHEAD_TIME}, "
            f"MIN={GAZEBO_LOOKAHEAD_MIN}, "
            f"MAX={GAZEBO_LOOKAHEAD_MAX}"
        )

    # ======================================================
    # ODOMETRY CALLBACK
    # ======================================================

    def state_cb(self, msg):

        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        self.v = msg.twist.twist.linear.x

        if self.use_gazebo:

            self.odom_frames = (
                msg.header.frame_id,
                msg.child_frame_id
            )

        else:

            self.update_yaw(
                msg.pose.pose.orientation
            )

    # ======================================================
    # TARGET VELOCITY CALLBACK
    # ======================================================

    def target_velocity_cb(self, msg):

        self.target_v = max(
            float(msg.data),
            0.0
        )

        self.target_velocity_received = True

    # ======================================================
    # UPDATE YAW
    # ======================================================

    def update_yaw(self, q):

        self.yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

    # ======================================================
    # PATH CALLBACK
    # ======================================================

    def path_cb(self, msg):

        self.waypoints = msg.poses

        points = np.array(
            [
                (
                    pose.pose.position.x,
                    pose.pose.position.y
                )
                for pose in msg.poses
            ],
            dtype=float
        ).reshape(-1, 2)

        if np.array_equal(points, self.path_xy):
            return

        self.path_xy = points

        self.last_idx = 0
        self.path_curvature = np.zeros(len(points))

        if len(points) < 2:

            self.path_distances = np.empty(0)

            return

        segments = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(segments, axis=1)

        self.path_distances = np.concatenate(
            ([0.0], np.cumsum(segment_lengths))
        )

        incoming, outgoing = segments[:-1], segments[1:]
        cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        chord_lengths = np.linalg.norm(points[2:] - points[:-2], axis=1)
        denominator = segment_lengths[:-1] * segment_lengths[1:] * chord_lengths
        np.divide(
            2.0 * np.abs(cross), denominator,
            out=self.path_curvature[1:-1], where=denominator > 1e-6
        )

    def gazebo_lookahead(self, progress):
        straight_lookahead = np.clip(
            GAZEBO_LOOKAHEAD_TIME * self.v, GAZEBO_LOOKAHEAD_MIN, GAZEBO_LOOKAHEAD_MAX
        )
        distance_ahead = self.path_distances - progress
        # Fade the influence in on approach and out after passing the bend.
        weight = np.maximum(0.0, 1.0 - np.maximum(
            distance_ahead / GAZEBO_CURVE_PREVIEW,
            -distance_ahead / GAZEBO_LOOKAHEAD_MIN,
        ))
        curve_blend = min(1.0, float(np.max(weight * self.path_curvature)) / GAZEBO_TIGHT_CURVATURE)
        return straight_lookahead + curve_blend * (GAZEBO_LOOKAHEAD_MIN - straight_lookahead)

    # ======================================================
    # LOOKAHEAD TARGET
    # ======================================================

    def lookahead_target(self, tracking_position):

        if len(self.path_xy) == 1:

            return self.path_xy[0]

        starts = self.path_xy[self.last_idx:-1]

        segments = (
            self.path_xy[self.last_idx + 1:] - starts
        )

        offsets = (
            tracking_position - starts
        )

        lengths_squared = np.sum(
            segments * segments,
            axis=1
        )

        fractions = np.divide(
            np.sum(offsets * segments, axis=1),
            lengths_squared,
            out=np.zeros(len(segments)),
            where=lengths_squared > 0.0
        ).clip(0.0, 1.0)

        projections = (
            starts + fractions[:, None] * segments
        )

        nearest = int(
            np.argmin(
                np.sum(
                    (projections - tracking_position) ** 2,
                    axis=1
                )
            )
        )

        self.last_idx += nearest

        segment_start, segment_end = (
            self.path_distances[
                self.last_idx:self.last_idx + 2
            ]
        )

        progress = (
            segment_start
            + fractions[nearest] * (segment_end - segment_start)
        )

        if self.use_gazebo:
            lookahead = self.gazebo_lookahead(progress)
        else:
            lookahead = np.clip(K_LD * self.target_v, LD_MIN, LD_MAX)
        target_distance = progress + lookahead
        self.get_logger().info(
            f"Effective Lookahead: {lookahead:.2f} m | "
            f"Progress: {progress:.2f} m"
        )

        return [
            np.interp(
                target_distance,
                self.path_distances,
                coordinate
            )
            for coordinate in self.path_xy.T
        ]

    # ======================================================
    # STOP CALLBACK
    # ======================================================

    def stop_cb(self, msg):

        self.stop_signal = bool(msg.data)

        if self.stop_signal:

            self.get_logger().info(
                "Stop signal received!"
            )

    # ======================================================
    # CONTROL LOOP
    # ======================================================

    def control_loop(self):

        # Wait until Path is available
        if len(self.path_xy) < 2:
            return

        # Wait until target velocity is received
        if not self.target_velocity_received:
            return

        # --------------------------------------------------
        # Update Yaw using TF in Gazebo
        # --------------------------------------------------

        if self.use_gazebo:

            if not self.odom_frames or not all(self.odom_frames):
                return

            odom_frame, base_frame = self.odom_frames

            try:

                transform = self.tf_buffer.lookup_transform(
                    odom_frame,
                    base_frame,
                    Time()
                )

            except TransformException:

                return

            self.update_yaw(
                transform.transform.rotation
            )

        # --------------------------------------------------
        # 1. Choose the tracking point and lookahead
        # --------------------------------------------------

        tracking_position = np.array([self.x, self.y])
        if self.use_gazebo:
            tracking_position -= GAZEBO_REAR_AXLE_OFFSET * np.array([
                math.cos(self.yaw), math.sin(self.yaw)
            ])

        # --------------------------------------------------
        # 2. Find Lookahead Target Point
        # --------------------------------------------------

        target_x, target_y = self.lookahead_target(tracking_position)

        # --------------------------------------------------
        # 3. Steering Calculation
        # --------------------------------------------------

        dx = target_x - tracking_position[0]
        dy = target_y - tracking_position[1]

        local_y = (
            -dx * math.sin(self.yaw)
            + dy * math.cos(self.yaw)
        )

        steer_rad = math.atan2(
            2.0 * WHEELBASE * local_y,
            dx**2 + dy**2
        )

        final_steer = np.clip(
            math.degrees(steer_rad),
            -MAX_STEER_DEG,
            MAX_STEER_DEG
        )
        self.get_logger().info(
            f"Yaw: {math.degrees(self.yaw):.2f} | "
            f"Speed: {self.v:.2f} | "
            f"Raw steering: {math.degrees(steer_rad):.2f} | "
            f"Final steering: {final_steer:.2f} | "
            f"dx: {dx:.2f} | "
            f"dy: {dy:.2f} | "
            f"local_y: {local_y:.2f}"
        ) 
        self.get_logger().info(
            f"Gazebo Mode: {self.use_gazebo}"
        )
        
        # --------------------------------------------------
        # 4. Publish Steering Only
        # --------------------------------------------------

        self.steer_pub.publish(
            Float32(data=float(final_steer))
        )


# ==============================================================================
# MAIN
# ==============================================================================

def main(args=None):

    rclpy.init(args=args)

    node = SprintPurePursuitNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
