"""Tests for planning/motion.py (step 6): the step-10 helper around steps 4 and 5."""

import numpy as np

from control.static_guidance import correct_path, teach_path
from core.transforms import Pose, rotvec_to_matrix
from core.ur5e import ik_closest
from planning.collision import Box, CollisionModel
from planning.motion import plan_motion
from sim.cell import (Q_PARK, T_BASE_PARTREF, T_FLANGE_TOOL, WAYPOINT_NAMES, cell_obstacles,
                      measurement_joints, random_part_pose, taught_waypoints_in_base)
from sim.scene import MENAGERIE_JOINT_LIMITS as LIM
from sim.scene import MENAGERIE_UR5E_DH as DHM
from trajectories.joint import UR5E_LIMITS, sample_fixed_rate, waypoints

TAUGHT = teach_path(T_BASE_PARTREF, taught_waypoints_in_base(), WAYPOINT_NAMES)
Q_MEAS = measurement_joints(DHM)


def guided(T_base_part):
    res = correct_path(T_base_part, TAUGHT, Q_MEAS, dh=DHM, joint_limits=LIM, T_flange_tool=T_FLANGE_TOOL)
    assert res.accepted, res.reason
    cm = CollisionModel(DHM, cell_obstacles(T_base_part), margin=0.02, T_flange_tool=T_FLANGE_TOOL)
    return res.q_path, cm


def test_free_transfer_is_a_direct_line_and_the_path_is_unchanged():
    q_path, cm = guided(T_BASE_PARTREF)
    plan = plan_motion(cm, Q_MEAS, q_path, LIM)
    assert plan.ok and plan.transfer == "direct"
    np.testing.assert_array_equal(plan.waypoints, q_path)


def test_blocked_transfer_goes_through_rrt_and_the_timed_trajectory_is_collision_free():
    """park -> measurement crosses the fixture wall: RRT, then step 5 times it at 8 ms."""
    rng = np.random.default_rng(4)
    for k in range(3):
        q_path, cm = guided(random_part_pose(rng))
        plan = plan_motion(cm, Q_PARK, q_path, LIM, seed=k)
        assert plan.ok and plan.transfer == "rrt", plan.reason
        np.testing.assert_array_equal(plan.waypoints[-len(q_path):], q_path)  # process path untouched
        n_tr = len(plan.waypoints) - len(q_path) + 1  # transfer waypoints, ending at q_path[0]
        _, q_tr, _, _ = sample_fixed_rate(waypoints(Q_PARK, plan.waypoints[:n_tr], UR5E_LIMITS), dt=0.008)
        _, q_pr, _, _ = sample_fixed_rate(waypoints(q_path[0], q_path, UR5E_LIMITS), dt=0.008)
        clear_tr = min(cm.clearance(qk).distance for qk in q_tr)             # tool must clear the part
        clear_pr = min(cm.clearance(qk, process=True).distance for qk in q_pr)  # tool may touch it
        assert min(clear_tr, clear_pr) >= cm.margin, (clear_tr, clear_pr, k)  # every 8 ms setpoint


def test_same_seed_same_plan():
    q_path, cm = guided(T_BASE_PARTREF)
    a = plan_motion(cm, Q_PARK, q_path, LIM, seed=3)
    b = plan_motion(cm, Q_PARK, q_path, LIM, seed=3)
    np.testing.assert_array_equal(a.waypoints, b.waypoints)


def test_process_path_through_an_obstacle_is_rejected_not_replanned():
    q_path, _ = guided(T_BASE_PARTREF)
    clamp = Box("clamp", Pose(np.eye(3), [0.5, 0.2, 0.13], "base", "clamp"), np.array([0.02, 0.02, 0.03]))
    cm = CollisionModel(DHM, cell_obstacles() + (clamp,), margin=0.02, T_flange_tool=T_FLANGE_TOOL)
    plan = plan_motion(cm, Q_MEAS, q_path, LIM)
    assert not plan.ok and plan.waypoints is None
    assert plan.reason.startswith("process path: ") and "clamp" in plan.reason


def test_transfer_failure_is_reported():
    q_path, cm = guided(T_BASE_PARTREF)
    q_hit = Q_PARK.copy()
    q_hit[0] = -2.2
    plan = plan_motion(cm, q_hit, q_path, LIM)
    assert not plan.ok and plan.reason.startswith("transfer: start in collision")


def test_transfer_that_pushes_the_tool_into_the_part_is_rejected():
    """Flange 6 cm above the part top, tool pointing down: the 10 cm tool is 4 cm inside
    the part. Allowed on the process path, never as the end of a transfer."""
    q_path, _ = guided(T_BASE_PARTREF)
    # No floor here: the tool's tip is below the floor too, and we want the PART to be the reason.
    cm = CollisionModel(DHM, cell_obstacles(), margin=0.02, floor_z=None, T_flange_tool=T_FLANGE_TOOL)
    T_down = Pose(rotvec_to_matrix([np.pi, 0, 0]), T_BASE_PARTREF.t + [0, 0, 0.06], "base", "flange")
    q_low = ik_closest(T_down, Q_MEAS, DHM)
    assert cm.in_collision(q_low) and not cm.in_collision(q_low, process=True)
    plan = plan_motion(cm, Q_MEAS, [q_low], LIM)
    assert not plan.ok and plan.reason.startswith("transfer: goal in collision") and "tool vs part" in plan.reason


def test_joint_limits_and_empty_path_are_reported():
    q_path, cm = guided(T_BASE_PARTREF)
    plan = plan_motion(cm, Q_MEAS, np.zeros((0, 6)), LIM)
    assert not plan.ok and plan.reason.startswith("empty q_path")
    bad = q_path.copy()
    bad[2, 2] = 3.5  # elbow beyond the sim's +-pi
    plan = plan_motion(cm, Q_MEAS, bad, LIM)
    assert not plan.ok and plan.reason.startswith("q_path[2] outside joint limits")
    q_out = Q_MEAS.copy()
    q_out[2] = -3.5
    plan = plan_motion(cm, q_out, q_path, LIM)
    assert not plan.ok and plan.reason.startswith("q_now outside joint limits")
