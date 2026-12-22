"""Comprehensive unit & edge-case tests for LocalPlannerCore (2027 Shell Eco-marathon Rules)."""

import math
import os
import numpy as np
import pytest

from shell_planning.local_planner_core import (
    Costmap2D,
    LocalPlannerCore,
    LocalPlannerParams,
    ObstacleTracker,
    PlannerState,
)


def make_straight_track(length=100.0, step=1.0, half_w=4.15):
    xs = np.arange(0.0, length + 0.1, step)
    path = np.column_stack([xs, np.zeros_like(xs)])
    left = np.column_stack([xs, np.full_like(xs, +half_w)])
    right = np.column_stack([xs, np.full_like(xs, -half_w)])
    return path, left, right


def test_clean_cruise_and_speed():
    path, left, right = make_straight_track()
    lp = LocalPlannerCore()
    lp.set_global_path(path, left, right)

    res = lp.plan((2.0, 0.0, 0.0), car_speed=3.5, obstacles=[])
    assert res is not None
    assert res.state == PlannerState.CRUISE
    assert not res.stop_signal
    assert res.selected is not None
    assert abs(res.selected.d_target) < 0.2
    assert res.solve_time_ms < 50.0  # typically 3-10 ms


def test_surprise_obstacle_dodge_and_signals():
    path, left, right = make_straight_track()
    lp = LocalPlannerCore()
    lp.set_global_path(path, left, right)

    # Surprise cone right on centerline at x = 14 m
    res = lp.plan((0.0, 0.0, 0.0), car_speed=3.0, obstacles=[(14.0, 0.0, 0.5)])
    assert res is not None
    assert res.state in (PlannerState.AVOID_LEFT, PlannerState.AVOID_RIGHT)
    assert not res.stop_signal
    assert res.selected is not None
    assert res.selected.feasible
    assert abs(res.selected.d_target) > 1.2
    assert res.signals.horn is True
    assert res.signals.turn_left or res.signals.turn_right
    # Verify Art. 47 curvature limit
    assert np.max(np.abs(res.selected.kappa)) <= lp.prm.max_curvature + 1e-6


def test_twin_pillar_gate_no_local_minimum():
    path, left, right = make_straight_track()
    lp = LocalPlannerCore()
    lp.set_global_path(path, left, right)

    # Twin-pillar gate at x=16 m with 4.6 m center-to-center (3.6 m clear gap)
    obstacles = [(16.0, +2.3, 0.45), (16.0, -2.3, 0.45)]
    res = lp.plan((0.0, 0.0, 0.0), car_speed=3.0, obstacles=obstacles)
    assert res is not None
    assert res.selected is not None
    assert res.selected.feasible
    assert not res.stop_signal
    # Should thread straight through the center gap
    assert abs(res.selected.d_target) < 0.6


def test_full_blockade_estop_and_recovery_hysteresis():
    path, left, right = make_straight_track()
    prm = LocalPlannerParams(estop_clear_ticks=3)
    lp = LocalPlannerCore(prm)
    lp.set_global_path(path, left, right)

    # Wall of obstacles completely blocking the 8.3 m track at x=12 m
    wall = [(12.0, y, 0.8) for y in np.linspace(-3.5, 3.5, 9)]
    res_block = lp.plan((0.0, 0.0, 0.0), car_speed=3.0, obstacles=wall)
    assert res_block.state == PlannerState.EMERGENCY_STOP
    assert res_block.stop_signal is True
    assert res_block.signals.hazard_lights is True
    assert res_block.signals.brake_light is True

    # Clear track: must stay in EMERGENCY_STOP for first 2 ticks (hysteresis)
    res_c1 = lp.plan((0.0, 0.0, 0.0), car_speed=0.0, obstacles=[])
    assert res_c1.state == PlannerState.EMERGENCY_STOP
    res_c2 = lp.plan((0.0, 0.0, 0.0), car_speed=0.0, obstacles=[])
    assert res_c2.state == PlannerState.EMERGENCY_STOP
    # 3rd consecutive clear tick exits E-stop
    res_c3 = lp.plan((0.0, 0.0, 0.0), car_speed=0.0, obstacles=[])
    assert res_c3.state == PlannerState.CRUISE
    assert res_c3.stop_signal is False


def test_slam_occupancy_grid_avoidance():
    path, left, right = make_straight_track()
    lp = LocalPlannerCore()
    lp.set_global_path(path, left, right)

    # Build a 40m x 20m SLAM OccupancyGrid @ 0.2m resolution, obstacle ONLY in grid at (15, 0)
    res_m = 0.2
    w, h = 200, 100
    grid = np.zeros((h, w), dtype=np.int8)
    # origin = (0, -10) -> world (15, 0) is col=75, row=50
    grid[47:54, 72:79] = 100
    costmap = Costmap2D(data=grid, resolution=res_m, origin_x=0.0, origin_y=-10.0)

    res = lp.plan((0.0, 0.0, 0.0), car_speed=3.0, obstacles=[], costmap=costmap)
    assert res is not None
    assert res.selected is not None
    assert res.selected.feasible
    assert not res.stop_signal
    assert abs(res.selected.d_target) > 1.2


def test_zero_radius_obstacle_sanitized():
    path, left, right = make_straight_track()
    lp = LocalPlannerCore()
    lp.set_global_path(path, left, right)

    # Perception forgot to populate radius (r=0.0)
    res = lp.plan((0.0, 0.0, 0.0), car_speed=3.0, obstacles=[(14.0, 0.0, 0.0)])
    assert res is not None
    assert res.selected is not None
    assert abs(res.selected.d_target) > 1.0


def test_wet_weather_reduces_corner_speed():
    # Curved track R = 10 m
    theta = np.linspace(0.0, math.pi / 2.0, 60)
    r_arc = 10.0
    path = np.column_stack([r_arc * np.sin(theta), r_arc * (1.0 - np.cos(theta))])

    lp_dry = LocalPlannerCore(LocalPlannerParams(wet_weather=False, v_max=6.0))
    lp_dry.set_global_path(path)
    res_dry = lp_dry.plan((0.0, 0.0, 0.0), car_speed=5.0)

    lp_wet = LocalPlannerCore(LocalPlannerParams(wet_weather=True, v_max=6.0))
    lp_wet.set_global_path(path)
    res_wet = lp_wet.plan((0.0, 0.0, 0.0), car_speed=5.0)

    assert np.mean(res_wet.selected.v) < np.mean(res_dry.selected.v)


def test_stop_and_go_zone_and_pullover():
    path, left, right = make_straight_track()
    lp = LocalPlannerCore(LocalPlannerParams(stop_zone_hold_sec=2.0))
    lp.set_global_path(path, left, right)
    lp.set_stop_zones([(20.0, 0.0)])

    # Approaching stop zone -> STOP_AND_GO with v decelerating to 0
    res_app = lp.plan((5.0, 0.0, 0.0), car_speed=3.0, now_sec=1.0)
    assert res_app.state == PlannerState.STOP_AND_GO
    assert res_app.signals.brake_light is True
    assert res_app.selected.v[-1] == 0.0

    # At stop zone, stopped -> hold for 2.0s then complete
    res_hold = lp.plan((19.8, 0.0, 0.0), car_speed=0.0, now_sec=10.0)
    assert res_hold.stop_signal is True
    res_done = lp.plan((19.8, 0.0, 0.0), car_speed=0.0, now_sec=12.5)
    assert res_done.stop_signal is False
    assert res_done.state == PlannerState.CRUISE

    # Fault pullover (Art. 18c)
    res_pull = lp.plan((30.0, 0.0, 0.0), car_speed=2.0, pullover_requested=True)
    assert res_pull.state == PlannerState.SAFE_PULLOVER
    assert res_pull.signals.hazard_lights is True
    assert res_pull.selected.d_target < -1.5  # pulls to right edge


def test_near_finish_line_graceful_termination():
    path, left, right = make_straight_track(length=50.0)
    lp = LocalPlannerCore()
    lp.set_global_path(path, left, right)

    res = lp.plan((46.0, 0.0, 0.0), car_speed=2.0)
    assert res is not None
    assert len(res.stitched_xyyawv) >= 3
    assert res.stitched_xyyawv[-1, 0] <= 50.1

    # Past finish line -> clean stop
    res_end = lp.plan((49.8, 0.0, 0.0), car_speed=0.5)
    assert res_end.stop_signal is True


def test_obstacle_tracker_ghost_rejection_and_dropout_holdover():
    tracker = ObstacleTracker(confirm_hits=2, hold_sec=0.6, match_dist=0.9)

    # Frame 1: real cone at (10, 0) + 1-frame GHOST at (5, 0) -> neither confirmed yet
    c1 = tracker.update([(10.0, 0.0, 0.45), (5.0, 0.0, 0.5)], now_sec=0.0)
    assert len(c1) == 0

    # Frame 2 (0.1s later): real cone still near (10.15, -0.05), ghost vanished -> real cone confirmed, ghost ignored!
    c2 = tracker.update([(10.15, -0.05, 0.0)], now_sec=0.1)
    assert len(c2) == 1
    assert abs(c2[0][0] - 10.08) < 0.2

    # Frame 3 (0.3s later): real cone DROPS OUT (sensor blink) -> still remembered via hold-over!
    c3 = tracker.update([], now_sec=0.3)
    assert len(c3) == 1

    # Frame 4 (1.1s later): real cone gone > hold_sec -> cleanly expired
    c4 = tracker.update([], now_sec=1.1)
    assert len(c4) == 0


def test_standalone_local_only_blind_mode():
    _, left, right = make_straight_track(length=120.0)
    lp = LocalPlannerCore(LocalPlannerParams(sensor_range_m=25.0))
    # Notice: set_global_path() is NEVER called! Pure blind local-only mode!
    lp.update_from_live_boundaries((5.0, 0.0, 0.0), left, right)
    res = lp.plan((5.0, 0.0, 0.0), car_speed=3.0, obstacles=[(18.0, 0.0, 0.5)])
    assert res is not None
    assert lp.local_only_mode is True
    assert res.selected is not None and res.selected.feasible
    assert abs(res.selected.d_target) > 1.0
    assert not res.stop_signal


def test_local_only_anti_reversal_full_loop():
    """
    Regression test for 2027 Rules Art. 15 & Ignition Gazebo /odom yaw=0 bug:
    Driving around a full 360-deg closed circular track in local_only mode must
    NEVER flip 180 deg backwards at yaw > 90 deg, 180 deg, or -90 deg — even if
    reported car_yaw is permanently frozen at 0.0 or jumps by 180 deg!
    """
    R = 35.0
    hw = 4.15
    thetas = np.linspace(0.0, 2.0 * math.pi, 181)  # closed loop, CCW from (R, 0) heading +Y (90 deg)
    # Start at bottom (0, -R) heading +X (0 deg) so initial yaw=0 aligns with track start
    ang = thetas - 0.5 * math.pi
    cx = R * np.cos(ang)
    cy = R * np.sin(ang)
    # Left wall is inner (R - hw), right wall is outer (R + hw) for CCW loop
    left = np.column_stack([(R - hw) * np.cos(ang), (R - hw) * np.sin(ang)])
    right = np.column_stack([(R + hw) * np.cos(ang), (R + hw) * np.sin(ang)])

    lp = LocalPlannerCore(LocalPlannerParams(sensor_range_m=25.0, horizon_length=25.0))
    # Walk 90% of the 360-deg loop with car_yaw FROZEN at 0.0 (worst-case broken /odom!)
    for idx in range(0, 160, 2):
        x, y = float(cx[idx]), float(cy[idx])
        true_tx = -math.sin(ang[idx])
        true_ty = math.cos(ang[idx])
        # Inject both frozen 0.0 yaw AND occasional 180-deg spike!
        bad_yaw = math.pi if (idx % 20 == 10) else 0.0
        lp.update_from_live_boundaries((x, y, bad_yaw), left, right)
        res = lp.plan((x, y, bad_yaw), car_speed=3.5)
        assert res is not None and res.selected is not None and res.selected.feasible
        # Verify published path goes strictly FORWARD along true CCW tangent
        p_vec = res.stitched_xyyawv[min(10, len(res.stitched_xyyawv) - 1), :2] - res.stitched_xyyawv[0, :2]
        dot = float(p_vec[0] * true_tx + p_vec[1] * true_ty)
        assert dot > 0.0, (
            f"Path flipped backwards at idx={idx} (true_yaw={math.degrees(math.atan2(true_ty, true_tx)):.1f} deg, "
            f"p_vec=({p_vec[0]:.2f},{p_vec[1]:.2f}))"
        )


def test_close_range_slalom_evasion_no_false_estop():
    """
    Regression test for Gazebo Obstacle #3 E-stop deadlock:
    When the car arrives ~3.2 m directly in front of a single cone on an 8.3 m road
    with ~5 m of empty lane to the left (and another alternating cone 10 m further ahead),
    the planner MUST compute a collision-free evasive curve into the open lane instead
    of deadlocking in EMERGENCY_STOP.
    """
    _, left, right = make_straight_track(length=120.0, half_w=4.15)
    lp = LocalPlannerCore(LocalPlannerParams(sensor_range_m=25.0, horizon_length=30.0))
    # Car at x=10.0, y=-1.01, heading slightly left (+5.7 deg) toward open lane
    pose = (10.0, -1.01, math.radians(5.7))
    # Cone #3 directly ahead at dx=+3.2m, y=-1.69; Cone #4 alternating on left at dx=+13.1m, y=+2.32
    obs = [(13.2, -1.69, 0.45), (23.1, +2.32, 0.45)]
    lp.update_from_live_boundaries(pose, left, right)
    res = lp.plan(pose, car_speed=2.5, obstacles=obs)
    assert res is not None
    assert res.state != PlannerState.EMERGENCY_STOP
    assert not res.stop_signal
    assert res.selected is not None and res.selected.feasible
    assert res.selected.d_target > 0.0
    assert res.selected.min_clearance >= 0.05
