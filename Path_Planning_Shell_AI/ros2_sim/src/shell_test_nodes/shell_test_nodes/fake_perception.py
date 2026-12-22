# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import Polygon, Point32
# from std_msgs.msg import Float64MultiArray


# class FakePerception(Node):

#     def __init__(self):
#         super().__init__('fake_perception')

#         self.track_pub = self.create_publisher(Polygon, '/track_boundary', 10)
#         self.obs_pub = self.create_publisher(Float64MultiArray, '/obstacle_pose', 10)

#         self.timer = self.create_timer(1.0, self.publish_data)
#         self.get_logger().info("Fake Perception node started")

#     # def publish_data(self):
#     #     # ---------- TRACK BOUNDARY ----------
#     #     poly = Polygon()

#     #     boundary = [
#     #         (0.0, 0.0),
#     #         (200.0, 0.0),
#     #         (200.0, 120.0),
#     #         (180.0, 140.0),
#     #         (160.0, 120.0),
#     #         (140.0, 140.0),
#     #         (120.0, 120.0),
#     #         (100.0, 140.0),
#     #         (80.0, 120.0),
#     #         (60.0, 140.0),
#     #         (40.0, 120.0),
#     #         (0.0, 120.0)
#     #     ]

#     #     for x, y in boundary:
#     #         p = Point32()
#     #         p.x = float(x)
#     #         p.y = float(y)
#     #         p.z = 0.0
#     #         poly.points.append(p)

#     #     self.track_pub.publish(poly)

#     #     # ---------- OBSTACLES ----------
#     #     obs_msg = Float64MultiArray()
#     #     obs_msg.data = [
#     #         50.0, 60.0,
#     #         70.0, 70.0,
#     #         100.0, 80.0,
#     #         130.0, 100.0,
#     #         160.0, 110.0,
#     #     ]
#     #     self.obs_pub.publish(obs_msg)

#     def publish_data(self):
#         # ---------- TRACK BOUNDARY (Urban Eco-Shell Style) ----------
#         poly = Polygon()

#         # Approximate urban loop with smooth turns & chicane
#         boundary = [
#             # Start straight
#             (0.0, 0.0),
#             (80.0, 0.0),
#             (140.0, 0.0),

#             # First wide right turn
#             (160.0, 10.0),
#             (175.0, 25.0),
#             (180.0, 45.0),
#             (180.0, 70.0),

#             # Long straight
#             (180.0, 100.0),
#             (180.0, 130.0),

#             # Top curve (left)
#             (170.0, 145.0),
#             (150.0, 155.0),
#             (120.0, 155.0),

#             # Urban chicane section
#             (105.0, 145.0),
#             (90.0, 155.0),
#             (75.0, 145.0),
#             (60.0, 155.0),

#             # Left straight
#             (40.0, 150.0),
#             (20.0, 140.0),
#             (5.0, 120.0),

#             # Downward straight
#             (0.0, 100.0),
#             (0.0, 70.0),
#             (0.0, 40.0),

#             # Final curve back to start
#             (5.0, 20.0),
#             (15.0, 5.0),
#             (0.0, 0.0)  # close loop
#         ]

#         for x, y in boundary:
#             p = Point32()
#             p.x = float(x)
#             p.y = float(y)
#             p.z = 0.0
#             poly.points.append(p)

#         self.track_pub.publish(poly)

#         # ---------- OBSTACLES (Urban cones / checkpoints) ----------
#         obs_msg = Float64MultiArray()
#         obs_msg.data = [
#             # Straight section
#             50.0, 10.0,
#             100.0, 10.0,

#             # First curve
#             160.0, 40.0,

#             # Long straight
#             170.0, 90.0,

#             # Top section
#             140.0, 150.0,

#             # Chicane cones
#             95.0, 145.0,
#             75.0, 145.0,

#             # Left section
#             30.0, 135.0,

#             # Bottom straight
#             10.0, 60.0,
#         ]

#         self.obs_pub.publish(obs_msg)

#         self.get_logger().info(
#             f"Published track with {len(poly.points)} points and {len(obs_msg.data)//2} obstacles"
#         )


# def main():
#     rclpy.init()
#     node = FakePerception()
#     rclpy.spin(node)
#     rclpy.shutdown()


# if __name__ == '__main__':
#     main()

import os
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.interpolate import splprep, splev
import rclpy
from rclpy.node import Node
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from geometry_msgs.msg import Point
from shell_interfaces.msg import Boundary, Obstacle, ObstacleArray


def build_smooth_shell_circuit(control_pts, track_width=8.3, num_samples=260):
    """
    Generates a C2-smooth closed-loop Shell Eco-marathon Autonomous Urban Concept track
    from a list of centerline control points, adhering strictly to Shell regulations:
      - Track width: 8.3m constant corridor (matching Gazebo track.dae width)
      - Smooth periodic cubic B-spline centerline with true orthogonal Left (+N) and Right (-N) walls
    Returns:
      left_pts, right_pts, spine_x, spine_y, nx_arr, ny_arr
    """
    pts = np.array(control_pts, dtype=float)
    # Periodic cubic B-spline through control points
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0.0, per=True, k=3)
    u_fine = np.linspace(0.0, 1.0, num_samples, endpoint=False)
    cx, cy = splev(u_fine, tck)
    dx, dy = splev(u_fine, tck, der=1)

    half_w = 0.5 * track_width
    left_pts = []
    right_pts = []
    nx_arr = np.zeros(num_samples)
    ny_arr = np.zeros(num_samples)

    for i in range(num_samples):
        norm = math.hypot(dx[i], dy[i]) + 1e-9
        tx, ty = dx[i] / norm, dy[i] / norm
        # Left normal (+90 deg CCW from driving tangent)
        nx, ny = -ty, tx
        nx_arr[i], ny_arr[i] = nx, ny
        left_pts.append((float(cx[i] + half_w * nx), float(cy[i] + half_w * ny)))
        right_pts.append((float(cx[i] - half_w * nx), float(cy[i] - half_w * ny)))

    # Close boundary loops
    left_pts.append(left_pts[0])
    right_pts.append(right_pts[0])
    return left_pts, right_pts, cx, cy, nx_arr, ny_arr


def place_frenet_obstacles(cx, cy, nx_arr, ny_arr, obs_specs):
    """
    Places cylinder obstacles using exact Frenet (station_idx, lateral_offset_d, radius)
    along the generated circuit so obstacles sit at exact lateral offsets inside the walls.
    """
    N = len(cx)
    obstacles = []
    for idx, d_offset, radius in obs_specs:
        i = idx % N
        ox = float(cx[i] + d_offset * nx_arr[i])
        oy = float(cy[i] + d_offset * ny_arr[i])
        obstacles.append((ox, oy, float(radius)))
    return obstacles


def generate_random_track_obstacles(left_pts, right_pts, num_obstacles=12, num_gates=2):
    """
    Randomly spawns obstacles strictly inside the track boundaries using a new random seed every call!
    Ensures every generated configuration is physically drivable (leaves at least one 3.2m passable gap
    at each longitudinal station, and spaces obstacles at least 12m apart longitudinally).
    Also randomly spawns 1 or 2 Twin-Cylinder Gates (two obstacles at the same station with a 4.7m gap).
    """
    rng = np.random.default_rng()  # Fresh OS entropy every single run!

    # Compute orthogonal track centerline and normal vectors from left_pts and right_pts
    n_pts = min(len(left_pts), len(right_pts)) - 1
    if n_pts < 20:
        return []

    cx = np.array([0.5 * (left_pts[i][0] + right_pts[i][0]) for i in range(n_pts)])
    cy = np.array([0.5 * (left_pts[i][1] + right_pts[i][1]) for i in range(n_pts)])
    wx = np.array([left_pts[i][0] - right_pts[i][0] for i in range(n_pts)])
    wy = np.array([left_pts[i][1] - right_pts[i][1] for i in range(n_pts)])
    widths = np.hypot(wx, wy)
    nx = wx / (widths + 1e-9)
    ny = wy / (widths + 1e-9)

    # Pick well-separated random station indices around the track loop
    total_stations = num_obstacles + num_gates
    candidate_indices = list(range(8, n_pts - 8))
    rng.shuffle(candidate_indices)

    chosen_indices = []
    min_station_gap = max(6, int(n_pts / (total_stations * 1.6)))
    for idx in candidate_indices:
        if all(min(abs(idx - c), n_pts - abs(idx - c)) >= min_station_gap for c in chosen_indices):
            chosen_indices.append(idx)
            if len(chosen_indices) >= total_stations:
                break

    chosen_indices.sort()
    gate_stations = set(rng.choice(chosen_indices, size=min(num_gates, len(chosen_indices)), replace=False))

    obstacles = []
    for i in chosen_indices:
        half_w = 0.5 * float(widths[i])
        rad = float(rng.uniform(0.40, 0.55))

        if i in gate_stations:
            # Spawn a Twin-Cylinder Gate at station i (left & right pillars with a 4.6m - 5.0m drivable gap)
            gate_half_gap = float(rng.uniform(2.25, min(2.55, half_w - 0.8)))
            ox1 = float(cx[i] + gate_half_gap * nx[i])
            oy1 = float(cy[i] + gate_half_gap * ny[i])
            ox2 = float(cx[i] - gate_half_gap * nx[i])
            oy2 = float(cy[i] - gate_half_gap * ny[i])
            obstacles.append((ox1, oy1, rad))
            obstacles.append((ox2, oy2, rad))
        else:
            # Spawn a single obstacle anywhere across the track width [-max_lat, +max_lat]
            # (from dead-center d=0.0 out to 1.0m from either wall!)
            max_lat = max(0.5, half_w - 1.15)
            d_offset = float(rng.uniform(-max_lat, max_lat))
            ox = float(cx[i] + d_offset * nx[i])
            oy = float(cy[i] + d_offset * ny[i])
            obstacles.append((ox, oy, rad))

    return obstacles


def generate_shell_custom_map(map_name):
    """
    Generates different Shell Eco-marathon Autonomous Urban Concept regulation circuits:
      - 'map1' (Default): Shell Urban Circuit Alpha
      - 'map2': Shell Urban Circuit Beta (Technical Double-Chicane & Hairpin Arena)
      - 'map3': Shell Urban Circuit Gamma (Deep Infield Hairpin Loop + Double Gates)
      - 'noisy': Real-World Messy Perception Stress-Test (NO planner safeguards yet!):
          1. Unequal & sparse boundary point counts (e.g. 140 pts on left wall, 85 pts on right wall, with random dropouts)
          2. +/- 0.30m Gaussian LiDAR/Camera jitter on every boundary point
          3. Unclosed gap (3.5m gap at loop closure)
          4. Reversed right_boundary point ordering (back-to-front vs front-to-back!)
          5. False-positive LiDAR clutter obstacles detected outside/on the track walls
          6. Obstacles with radius = 0.0 (unpopulated radius field from perception)
    """
    if map_name in ('noisy', 'noisy_aligned'):
        # Start from Circuit Beta's geometry, then corrupt it like raw LiDAR/Camera perception!
        left_clean, right_clean, obs_clean = generate_shell_custom_map('map2')
        rng = np.random.default_rng(42)

        # 1. Unequal point counts & random sensor dropouts + +/- 0.28m Gaussian noise on boundaries
        left_idx = sorted(rng.choice(len(left_clean) - 1, size=135, replace=False))
        right_idx = sorted(rng.choice(len(right_clean) - 1, size=82, replace=False))

        left_noisy = [
            (
                left_clean[i][0] + float(rng.normal(0.0, 0.25)),
                left_clean[i][1] + float(rng.normal(0.0, 0.25))
            )
            for i in left_idx
        ]
        right_noisy = [
            (
                right_clean[i][0] + float(rng.normal(0.0, 0.25)),
                right_clean[i][1] + float(rng.normal(0.0, 0.25))
            )
            for i in right_idx
        ]

        # 2. If 'noisy' (raw worst-case perception), reverse right_boundary order & add false-positive clutter!
        if map_name == 'noisy':
            right_noisy = list(reversed(right_noisy))

        # 3. Corrupt obstacles: some have radius=0.0, some have jitter, plus 4 false-positive wall/tree detections outside track!
        obstacles_noisy = []
        for k, (ox, oy, orad) in enumerate(obs_clean):
            jx = ox + float(rng.normal(0.0, 0.12))
            jy = oy + float(rng.normal(0.0, 0.12))
            # Simulate perception leaving radius=0.0 on half the obstacles
            r_sim = 0.0 if (k % 2 == 0) else orad
            obstacles_noisy.append((jx, jy, r_sim))

        # Add 4 false-positive LiDAR detections right on/outside the track walls
        obstacles_noisy.extend([
            ( 15.0,  -5.2, 0.8),   # False positive just outside bottom right wall
            ( 68.0,  50.0, 0.9),   # False positive on right wall
            (-10.0, 136.0, 0.8),   # False positive near top wall
            (-58.0,  70.0, 0.8),   # False positive outside left chicane
        ])
        return left_noisy, right_noisy, obstacles_noisy

    if map_name == 'map3':
        # Circuit Gamma: Deep Infield Hairpin Loop + Double Twin-Cylinder Gates + 14 Obstacles
        control_pts = [
            (-25.0,   0.0),
            (  0.0,   0.0),
            ( 30.0,   0.0),
            ( 58.0,   8.0),
            ( 68.0,  32.0),
            ( 68.0,  65.0),
            ( 68.0,  98.0),
            ( 55.0, 128.0),   # Top-right sweeping entry
            ( 32.0, 138.0),
            ( 15.0, 110.0),   # Deep Infield Hairpin entry (dives down into the middle of the circuit!)
            (  0.0,  82.0),   # Deep Infield Hairpin 180-deg apex!
            (-15.0, 110.0),   # Deep Infield Hairpin exit climbing back up
            (-35.0, 138.0),   # Top-left turnaround
            (-56.0, 122.0),
            (-42.0,  92.0),   # Left S-curve inward bend
            (-60.0,  62.0),   # Left S-curve outward bend
            (-45.0,  32.0),
            (-42.0,   8.0),
        ]
        left_pts, right_pts, cx, cy, nx_arr, ny_arr = build_smooth_shell_circuit(
            control_pts, track_width=8.3, num_samples=280
        )
        # 14 regulation cylinder obstacles (including 2 narrow Twin-Cylinder Gates + Infield Hairpin hazards + Slalom)
        obs_specs = [
            ( 20, +1.8, 0.45),   # Main straight obstacle (Left)
            ( 52, -1.9, 0.45),   # Right straight slalom 1 (Right)
            ( 64, +1.9, 0.45),   # Right straight slalom 2 (Left)
            ( 76, -2.35, 0.45),  # Gate #1 on Right Straight (Outer pillar)
            ( 76, +2.35, 0.45),  # Gate #1 on Right Straight (Inner pillar) -> 4.7m gap!
            ( 90, +1.8, 0.45),   # Right straight exit (Left)
            (118, -1.7, 0.45),   # Infield Hairpin entry obstacle
            (142, +1.7, 0.45),   # Infield Hairpin apex obstacle
            (165, -1.8, 0.45),   # Infield Hairpin exit obstacle
            (204, +1.9, 0.45),   # Left S-curve slalom 1 (Left)
            (218, -1.9, 0.45),   # Left S-curve slalom 2 (Right)
            (232, +1.9, 0.45),   # Left S-curve slalom 3 (Left)
            (248, -2.35, 0.45),  # Gate #2 on Return Straight (Outer pillar)
            (248, +2.35, 0.45),  # Gate #2 on Return Straight (Inner pillar) -> 4.7m gap!
        ]
        obstacles = place_frenet_obstacles(cx, cy, nx_arr, ny_arr, obs_specs)
        return left_pts, right_pts, obstacles

    if map_name == 'map2':
        # Circuit Beta: Inward Bus-Stop Chicane on the left + Top S-bend + Bottom-Right Hairpin
        control_pts = [
            (-25.0,   0.0),
            (  0.0,   0.0),
            ( 30.0,   0.0),
            ( 55.0,   6.0),
            ( 65.0,  28.0),
            ( 52.0,  52.0),   # Right inward bend
            ( 68.0,  78.0),   # Right outward apex
            ( 60.0, 108.0),
            ( 35.0, 132.0),   # Top-right curve
            (  5.0, 122.0),   # Top dip inward
            (-25.0, 135.0),   # Top-left apex
            (-50.0, 118.0),
            (-52.0,  90.0),
            (-36.0,  68.0),   # Left Bus-Stop Chicane (inward right)
            (-54.0,  46.0),   # Left Bus-Stop Chicane (outward left)
            (-50.0,  20.0),
            (-40.0,   4.0),
        ]
        left_pts, right_pts, cx, cy, nx_arr, ny_arr = build_smooth_shell_circuit(
            control_pts, track_width=8.3, num_samples=260
        )
        # 12 regulation cylinder obstacles (slaloms, curve apex hazards, and a 4.6m gate)
        obs_specs = [
            ( 18, -1.8, 0.45),   # Bottom straight obstacle 1 (Right)
            ( 30, +1.8, 0.45),   # Bottom straight obstacle 2 (Left)
            ( 68, -1.6, 0.45),   # Right S-bend entry hazard
            ( 88, +1.7, 0.45),   # Right S-bend exit hazard
            (122, -2.3, 0.45),   # Top Gate (Right pillar)
            (122, +2.3, 0.45),   # Top Gate (Left pillar) -> 4.6m gap in middle!
            (148, +1.9, 0.45),   # Top-left curve hazard
            (178, -1.9, 0.45),   # Left slalom 1 (Right)
            (192, +1.9, 0.45),   # Left Bus-Stop Chicane apex (Left)
            (206, -1.9, 0.45),   # Left Bus-Stop Chicane exit (Right)
            (220, +1.8, 0.45),   # Lower-left slalom (Left)
            (234, -1.8, 0.45),   # Final corner entry (Right)
        ]
        obstacles = place_frenet_obstacles(cx, cy, nx_arr, ny_arr, obs_specs)
        return left_pts, right_pts, obstacles

    # Default ('map1'): Shell Urban Circuit Alpha
    # Mirrors the Gazebo track scale (~125m x 145m, 8.3m width) but shifts the S-chicane
    # to the TOP straight, puts an outward stadium bend on the LEFT, and distributes
    # 11 obstacles across three distinct zones (Main Straight Gate, Right Slalom, Top Chicane, Left Slalom)!
    control_pts = [
        (-25.0,   0.0),
        (  0.0,   0.0),
        ( 28.0,   0.0),
        ( 52.0,   5.0),   # Turn 1 entry
        ( 64.0,  25.0),   # Turn 1 exit
        ( 64.0,  55.0),   # Right straight (Zone 1: Fast 3-cone slalom)
        ( 64.0,  85.0),
        ( 66.0, 115.0),
        ( 52.0, 138.0),   # Top-right turn
        ( 28.0, 142.0),   # Top S-Chicane entry
        (  8.0, 124.0),   # Top S-Chicane inward apex!
        (-14.0, 144.0),   # Top S-Chicane outward apex!
        (-38.0, 138.0),   # Top-left corner
        (-52.0, 115.0),   # Left return straight top
        (-62.0,  85.0),   # Left outward stadium curve
        (-48.0,  55.0),   # Left inward S-sweep
        (-50.0,  25.0),   # Bottom-left approach
        (-40.0,   6.0),   # Final turn back to start straight
    ]
    left_pts, right_pts, cx, cy, nx_arr, ny_arr = build_smooth_shell_circuit(
        control_pts, track_width=8.3, num_samples=260
    )

    # 11 regulation cylinder obstacles (0.45m radius) placed in new challenging zones:
    obs_specs = [
        # Zone 1: Right Straight 3-Cylinder High-Speed Slalom
        ( 54, +1.9, 0.45),   # Slalom 1 (Left side)
        ( 67, -1.9, 0.45),   # Slalom 2 (Right side)
        ( 80, +1.9, 0.45),   # Slalom 3 (Left side)

        # Zone 2: Top S-Chicane Apex Obstacles (forces wide racing line through chicane)
        (115, -1.7, 0.45),   # Chicane first apex obstacle
        (134, +1.8, 0.45),   # Chicane second apex obstacle

        # Zone 3: Left Stadium Return Slalom + Twin-Cylinder Gate
        (168, -2.0, 0.45),   # Upper-left slalom (Right)
        (180, +2.0, 0.45),   # Mid-left slalom (Left)
        (194, -2.35, 0.45),  # Twin-Cylinder Gate (Outer/Right pillar)
        (194, +2.35, 0.45),  # Twin-Cylinder Gate (Inner/Left pillar) -> 4.7m gap in center!
        (208, -1.9, 0.45),   # Lower-left slalom 1 (Right)
        (221, +1.9, 0.45),   # Lower-left slalom 2 (Left)
    ]
    obstacles = place_frenet_obstacles(cx, cy, nx_arr, ny_arr, obs_specs)
    return left_pts, right_pts, obstacles


def extract_gazebo_track_from_dae(dae_path):
    """
    Parses the exact Gazebo track mesh (track.dae) at startup to extract:
    1. Left boundary (Cube.002 / Cube_003-mesh) in exact Gazebo world coordinates
    2. Right boundary (Cube.001 / Cube_001-mesh) in exact Gazebo world coordinates
    3. All 10 obstacle cylinders (Cylinder .. Cylinder.009) with exact world (x, y, radius)
    """
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}

    # 1. Read raw 3D vertex positions for each geometry id
    mesh_positions = {}
    for geom in root.findall('.//c:geometry', ns):
        gid = geom.attrib.get('id', '')
        for src in geom.findall('.//c:source', ns):
            sid = src.attrib.get('id', '')
            if sid.endswith('positions'):
                fa = src.find('c:float_array', ns)
                if fa is not None and fa.text:
                    vals = [float(v) for v in fa.text.strip().split()]
                    pts = [(vals[i], vals[i + 1], vals[i + 2]) for i in range(0, len(vals), 3)]
                    mesh_positions[gid] = pts

    left_pts = []
    right_pts = []
    obstacles = []

    # 2. Traverse visual_scene nodes to apply each object's 4x4 transform matrix
    for node in root.findall('.//c:visual_scene//c:node', ns):
        name = node.attrib.get('name', '')
        mat_el = node.find('c:matrix', ns)
        inst_geom = node.find('c:instance_geometry', ns)
        if mat_el is None or inst_geom is None:
            continue

        m = [float(v) for v in mat_el.text.strip().split()]
        # 4x4 row-major transform matrix:
        # x_w = m[0]*x + m[1]*y + m[2]*z + m[3]
        # y_w = m[4]*x + m[5]*y + m[6]*z + m[7]
        geom_url = inst_geom.attrib.get('url', '').lstrip('#')

        if name.startswith('Cylinder'):
            tx, ty = m[3], m[7]
            # Note: Gazebo loads track.dae with Y-up to Z-up (+90 deg X rotation: Y_gz = -Z_dae, Z_gz = Y_dae)
            # OR if track.stl is Z-up: we keep (tx, ty) matching track.stl
            sx = math.hypot(m[0], m[4])
            obstacles.append((tx, ty, max(0.45, sx)))

        elif name in ('Cube.002', 'Cube.001') and geom_url in mesh_positions:
            raw_pts = mesh_positions[geom_url]
            # Extruded wall mesh has 8 vertices per cross-section along the 458-section loop
            num_sections = len(raw_pts) // 8
            wall_centerline = []
            for s in range(num_sections):
                chunk = raw_pts[s * 8 : (s + 1) * 8]
                mx = sum(p[0] for p in chunk) / 8.0
                my = sum(p[1] for p in chunk) / 8.0
                mz = sum(p[2] for p in chunk) / 8.0
                xw = m[0] * mx + m[1] * my + m[2] * mz + m[3]
                yw = m[4] * mx + m[5] * my + m[6] * mz + m[7]
                wall_centerline.append((xw, yw))

            # Subsample every 2nd cross-section (~229 points) and close the loop
            sampled = wall_centerline[::2]
            if sampled and math.hypot(sampled[0][0] - sampled[-1][0], sampled[0][1] - sampled[-1][1]) > 0.5:
                sampled.append(sampled[0])

            if name == 'Cube.002':
                left_pts = sampled
            else:
                right_pts = sampled

    # Sort obstacles in driving order along the return straight (top Y=83.6 down to Y=24.9)
    obstacles.sort(key=lambda o: -o[1])
    return left_pts, right_pts, obstacles


class FakePerception(Node):

    def __init__(self):
        super().__init__('fake_perception')

        self.declare_parameter('map_name', 'map1')
        map_name = self.get_parameter('map_name').get_parameter_value().string_value

        self.left_pub = self.create_publisher(Boundary, '/left_boundary', 10)
        self.right_pub = self.create_publisher(Boundary, '/right_boundary', 10)
        self.obs_pub = self.create_publisher(ObstacleArray, '/obstacles', 10)

        # Prefer the mesh from the simulator package in the active ROS workspace.
        dae_candidates = [
            os.path.expanduser('~/shell_urban_simulator/src/shell_car_model/track/meshes/track.dae'),
            os.path.join(os.path.expanduser('~'), 'Desktop/Racing_Team/shell_urban_simulator/src/shell_car_model/track/meshes/track.dae'),
            os.path.join(os.path.expanduser('~'), 'Desktop/racing team/shell_urban_simulator/src/shell_car_model/track/meshes/track.dae'),
            # Inside the control repository (track_testing_ws):
            os.path.join(os.path.dirname(__file__), '../../../../../../track_testing_ws/src/track_visualizer/meshes/track.dae'),
            # Direct relative to home:
            os.path.expanduser('~/shellsim/Shell-AI-control/track_testing_ws/src/track_visualizer/meshes/track.dae'),
        ]
        try:
            simulator_share = get_package_share_directory('shell_car_model')
        except PackageNotFoundError:
            pass
        else:
            dae_candidates.insert(0, os.path.join(simulator_share, 'track', 'meshes', 'track.dae'))
        dae_path = next((os.path.abspath(path) for path in dae_candidates if os.path.isfile(path)), None)

        self.is_random_mode = map_name.startswith('random')
        self.is_extreme_noisy = (map_name == 'extreme_noisy')
        self.is_real_noisy = (map_name == 'real_noisy')
        self._live_rng = np.random.default_rng()

        if map_name == 'gazebo':
            if dae_path is None:
                raise FileNotFoundError(
                    "Gazebo track.dae not found. Source the shell_car_model workspace."
                )
            self.left_points, self.right_points, self.obstacles = extract_gazebo_track_from_dae(dae_path)
            if not self.left_points or not self.right_points:
                raise ValueError(f"Gazebo track mesh has no usable boundaries: {dae_path}")
            self.get_logger().info(
                f"[map_name=gazebo] Loaded EXACT Gazebo track from {dae_path}: "
                f"{len(self.left_points)} left pts, {len(self.right_points)} right pts, "
                f"{len(self.obstacles)} cylinder obstacles."
            )
        elif self.is_extreme_noisy or self.is_real_noisy:
            # Mode A: Clean pre-surveyed track boundaries + live 10 Hz dynamic obstacle noise
            # - real_noisy:    realistic LiDAR/Camera (±0.10m jitter, 5% dropouts, occasional 1-frame ghosts)
            # - extreme_noisy: torture test (±0.22m jitter, 20% dropouts, 3 ghosts/frame = 30/s)
            left_clean, right_clean, obs_clean = generate_shell_custom_map('map2')
            n_c = min(len(left_clean), len(right_clean)) - 1
            self._center_pts = [
                (0.5 * (left_clean[i][0] + right_clean[i][0]), 0.5 * (left_clean[i][1] + right_clean[i][1]))
                for i in range(n_c)
            ]
            self.left_points = left_clean
            self.right_points = right_clean
            self._base_obstacles = obs_clean
            self.obstacles = list(obs_clean)
            mode_desc = (
                "REALISTIC 10 Hz LiDAR/Camera (±0.10m jitter, 5% dropouts, occasional ghosts)"
                if self.is_real_noisy
                else "TORTURE 10 Hz chaos (±0.22m jitter, 20% dropouts, 3 ghosts/tick)"
            )
            self.get_logger().info(
                f"[map_name={map_name}] Clean preloaded track + {mode_desc}: {len(self._base_obstacles)} real cones."
            )
        elif self.is_random_mode:
            # Pick which track geometry to use ('random_gazebo', 'random_map1', 'random_map2', 'random_map3', or 'random' which picks a random circuit too!)
            rng = np.random.default_rng()
            if map_name == 'random_gazebo' and dae_path:
                base_choice = 'gazebo'
                self.left_points, self.right_points, _ = extract_gazebo_track_from_dae(dae_path)
            else:
                if map_name in ('random_map1', 'random_map2', 'random_map3'):
                    base_choice = map_name.replace('random_', '')
                else:
                    base_choice = str(rng.choice(['map1', 'map2', 'map3', 'gazebo'] if dae_path else ['map1', 'map2', 'map3']))
                if base_choice == 'gazebo' and dae_path:
                    self.left_points, self.right_points, _ = extract_gazebo_track_from_dae(dae_path)
                else:
                    self.left_points, self.right_points, _ = generate_shell_custom_map(base_choice)

            self.base_choice = base_choice
            self.obstacles = generate_random_track_obstacles(self.left_points, self.right_points, num_obstacles=11, num_gates=2)
            self.get_logger().info(
                f"[RANDOMIZED PERCEPTION on '{base_choice}'] Spawned {len(self.obstacles)} random obstacles inside track boundaries!"
            )
        else:
            self.left_points, self.right_points, self.obstacles = generate_shell_custom_map(map_name)
            self.get_logger().info(
                f"[map_name={map_name}] Loaded Custom Shell Regulation Circuit: "
                f"{len(self.left_points)} left pts, {len(self.right_points)} right pts, "
                f"{len(self.obstacles)} cylinder obstacles."
            )

        pub_period = 0.1 if (self.is_extreme_noisy or self.is_real_noisy) else 1.0
        self.timer = self.create_timer(pub_period, self.publish_data)
        if map_name == 'random_live':
            # Re-randomize obstacles every 6 seconds live in RViz without even restarting the launch file!
            self.rand_timer = self.create_timer(6.0, self.rerandomize_callback)

    def rerandomize_callback(self):
        self.obstacles = generate_random_track_obstacles(self.left_points, self.right_points, num_obstacles=11, num_gates=2)
        self.get_logger().info(f"[LIVE RANDOMIZER] Re-spawned {len(self.obstacles)} new random obstacles inside track boundaries!")


    def publish_data(self):
        # ---------- LEFT & RIGHT BOUNDARIES ----------
        left = Boundary()
        right = Boundary()

        left.header.stamp = self.get_clock().now().to_msg()
        right.header.stamp = left.header.stamp
        left.header.frame_id = "map"
        right.header.frame_id = "map"

        for x, y in self.left_points:
            p = Point(x=float(x), y=float(y), z=0.0)
            left.points.append(p)

        for x, y in self.right_points:
            p = Point(x=float(x), y=float(y), z=0.0)
            right.points.append(p)

        self.left_pub.publish(left)
        self.right_pub.publish(right)

        # ---------- OBSTACLES ----------
        obs_array = ObstacleArray()
        obs_array.header.stamp = left.header.stamp
        obs_array.header.frame_id = "map"

        if self.is_extreme_noisy or self.is_real_noisy:
            dropout_p = 0.05 if self.is_real_noisy else 0.20
            jitter_std = 0.10 if self.is_real_noisy else 0.22
            zero_r_p = 0.15 if self.is_real_noisy else 0.40
            frame_obs = []
            for ox, oy, orad in self._base_obstacles:
                if float(self._live_rng.random()) < dropout_p:
                    continue  # simulated sensor dropout / occlusion
                jx = ox + float(self._live_rng.normal(0.0, jitter_std))
                jy = oy + float(self._live_rng.normal(0.0, jitter_std))
                r_sim = 0.0 if float(self._live_rng.random()) < zero_r_p else orad
                frame_obs.append((jx, jy, r_sim))
            # Inject 1-frame phantom GHOST obstacles (occasional in real_noisy, 3/frame in extreme_noisy)
            n_ghosts = (1 if float(self._live_rng.random()) < 0.15 else 0) if self.is_real_noisy else 3
            for _ in range(n_ghosts):
                gi = int(self._live_rng.integers(0, len(self._center_pts)))
                gx, gy = self._center_pts[gi]
                frame_obs.append((
                    gx + float(self._live_rng.uniform(-2.0, 2.0)),
                    gy + float(self._live_rng.uniform(-2.0, 2.0)),
                    0.50,
                ))
        else:
            frame_obs = self.obstacles

        for x, y, r in frame_obs:
            obs = Obstacle()
            obs.center.x = float(x)
            obs.center.y = float(y)
            obs.center.z = 0.0
            obs.radius = float(r)
            obs_array.obstacles.append(obs)

        self.obs_pub.publish(obs_array)

def main():
    rclpy.init()
    node = FakePerception()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()