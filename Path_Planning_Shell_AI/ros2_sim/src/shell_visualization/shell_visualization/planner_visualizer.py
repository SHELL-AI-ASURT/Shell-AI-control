import math
import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray

try:
    from tf2_ros import Buffer, TransformException, TransformListener
    TF2_AVAILABLE = True
except ImportError:
    TF2_AVAILABLE = False

# UPDATED IMPORTS
from shell_interfaces.msg import Trajectory, Boundary, ObstacleArray

class PlannerVisualizer(Node):

    def __init__(self):
        super().__init__('planner_visualizer')

        # ------------------ Subscriptions ------------------
        # 1. Left Boundary
        self.create_subscription(
            Boundary,
            '/left_boundary',
            self.left_cb,
            10
        )

        # 2. Right Boundary
        self.create_subscription(
            Boundary,
            '/right_boundary',
            self.right_cb,
            10
        )

        # 3. Obstacles (Custom Message)
        self.create_subscription(
            ObstacleArray,
            '/obstacles',
            self.obs_cb,
            10
        )

        # 4. Planned Path
        self.create_subscription(
            Trajectory,
            '/planned_path',
            self.path_cb,
            10
        )

        # 5. Live Vehicle Odometry (Mirrors Gazebo car + driven trail frame-by-frame in RViz!)
        self.create_subscription(
            Odometry,
            '/odom',
            self.odom_cb,
            10
        )

        # ------------------ Publisher ------------------
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/planner_markers',
            10
        )

        # ------------------ Stored data ------------------
        self.left_bound = None
        self.right_bound = None
        self.obstacles = None
        self.path = None
        self.odom = None
        self.trail = []
        if TF2_AVAILABLE:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
        else:
            self.tf_buffer = None
            self.tf_listener = None

        # Publish at 20Hz for smooth frame-by-frame Gazebo mirroring
        self.timer = self.create_timer(0.05, self.publish_markers)

        self.get_logger().info("Planner Visualizer Started (Shell Interfaces)")

    # =====================================================
    # Callbacks
    # =====================================================

    def left_cb(self, msg):
        self.left_bound = msg

    def right_cb(self, msg):
        self.right_bound = msg

    def obs_cb(self, msg):
        self.obstacles = msg

    def path_cb(self, msg):
        self.path = msg

    def odom_cb(self, msg):
        self.odom = msg
        px = float(msg.pose.pose.position.x)
        py = float(msg.pose.pose.position.y)
        if not self.trail or math.hypot(px - self.trail[-1][0], py - self.trail[-1][1]) > 0.20:
            # Reset trail if Gazebo car respawned back near start
            if self.trail and math.hypot(px - self.trail[-1][0], py - self.trail[-1][1]) > 15.0:
                self.trail = []
            self.trail.append((px, py))
            if len(self.trail) > 2500:
                self.trail = self.trail[-2500:]

    # =====================================================
    # Visualization Logic
    # =====================================================

    def publish_markers(self):
        markers = MarkerArray()
        marker_id = 0
        now = self.get_clock().now().to_msg()

        # -------------------------------------------------
        # 1. VISUALIZE LEFT BOUNDARY (Blue Line)
        # -------------------------------------------------
        if self.left_bound:
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = now
            m.ns = "boundaries"
            m.id = marker_id
            marker_id += 1
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.2  # Line width
            m.color.r = 0.0; m.color.g = 0.0; m.color.b = 1.0; m.color.a = 1.0 # Blue

            for pt in self.left_bound.points:
                p = Point()
                p.x = float(pt.x)
                p.y = float(pt.y)
                p.z = 0.0
                m.points.append(p)
            
            markers.markers.append(m)

        # -------------------------------------------------
        # 2. VISUALIZE RIGHT BOUNDARY (Red Line)
        # -------------------------------------------------
        if self.right_bound:
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = now
            m.ns = "boundaries"
            m.id = marker_id
            marker_id += 1
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.2
            m.color.r = 1.0; m.color.g = 0.0; m.color.b = 0.0; m.color.a = 1.0 # Red

            for pt in self.right_bound.points:
                p = Point()
                p.x = float(pt.x)
                p.y = float(pt.y)
                p.z = 0.0
                m.points.append(p)
            
            markers.markers.append(m)

        # -------------------------------------------------
        # 3. VISUALIZE OBSTACLES (Yellow Cylinders)
        # -------------------------------------------------
        if self.obstacles:
            for obs in self.obstacles.obstacles:
                m = Marker()
                m.header.frame_id = "map"
                m.header.stamp = now
                m.ns = "obstacles"
                m.id = marker_id
                marker_id += 1
                m.type = Marker.CYLINDER
                m.action = Marker.ADD
                
                m.pose.position.x = obs.center.x
                m.pose.position.y = obs.center.y
                m.pose.position.z = 0.5 # Raise it slightly

                # Use radius from message, or default
                d = obs.radius * 2.0 if obs.radius > 0 else 1.0
                m.scale.x = d
                m.scale.y = d
                m.scale.z = 1.0 # Height

                m.color.r = 1.0; m.color.g = 1.0; m.color.b = 0.0; m.color.a = 1.0 # Yellow

                markers.markers.append(m)

        # -------------------------------------------------
        # 4. VISUALIZE PLANNED PATH (Green Line)
        # -------------------------------------------------
        if self.path and len(self.path.points) > 0:
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = now
            m.ns = "path"
            m.id = marker_id
            marker_id += 1
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.3 # Thicker line
            m.color.r = 0.0; m.color.g = 1.0; m.color.b = 0.0; m.color.a = 1.0 # Green

            for tp in self.path.points:
                p = Point()
                p.x = float(tp.x)
                p.y = float(tp.y)
                p.z = 0.1 # Draw slightly above ground
                m.points.append(p)

            markers.markers.append(m)

        # -------------------------------------------------
        # 5. LIVE VEHICLE POSE & DRIVEN TRAIL (Syncs Gazebo -> RViz!)
        # -------------------------------------------------
        if self.odom is not None:
            car = Marker()
            car.header.frame_id = "map"
            car.header.stamp = now
            car.ns = "gazebo_car"
            car.id = 0
            car.type = Marker.CUBE
            car.action = Marker.ADD
            car.pose.position.x = float(self.odom.pose.pose.position.x)
            car.pose.position.y = float(self.odom.pose.pose.position.y)
            car.pose.position.z = 0.4
            # Prefer TF (odom -> base_link) orientation because Ignition Gazebo's /odom
            # bridge leaves pose.orientation stuck at yaw=0.
            car.pose.orientation = self.odom.pose.pose.orientation
            if (
                self.tf_buffer is not None
                and self.odom.header.frame_id
                and self.odom.child_frame_id
            ):
                try:
                    tf_msg = self.tf_buffer.lookup_transform(
                        self.odom.header.frame_id.lstrip('/'),
                        self.odom.child_frame_id.lstrip('/'),
                        Time(),
                    )
                    car.pose.orientation = tf_msg.transform.rotation
                except TransformException:
                    pass
            car.scale.x = 2.40
            car.scale.y = 1.25
            car.scale.z = 0.80
            car.color.r = 0.95; car.color.g = 0.15; car.color.b = 0.15; car.color.a = 0.95
            markers.markers.append(car)

        if len(self.trail) >= 2:
            tr = Marker()
            tr.header.frame_id = "map"
            tr.header.stamp = now
            tr.ns = "gazebo_trail"
            tr.id = 1
            tr.type = Marker.LINE_STRIP
            tr.action = Marker.ADD
            tr.scale.x = 0.15
            tr.color.r = 1.0; tr.color.g = 0.85; tr.color.b = 0.1; tr.color.a = 0.9
            for tx, ty in self.trail:
                tr.points.append(Point(x=tx, y=ty, z=0.05))
            markers.markers.append(tr)

        # Publish all markers
        self.marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = PlannerVisualizer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()