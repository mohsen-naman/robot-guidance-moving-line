"""Tests for planning/rrt.py (step 6): RRT-Connect + shortcutting."""

import numpy as np
import pytest

from planning.collision import CollisionModel
from planning.rrt import path_length, rrt_connect, shortcut
from sim.cell import Q_PARK, T_FLANGE_TOOL, cell_obstacles, measurement_joints
from sim.scene import MENAGERIE_JOINT_LIMITS as LIM
from sim.scene import MENAGERIE_UR5E_DH as DHM

CM = CollisionModel(DHM, cell_obstacles(), margin=0.02, T_flange_tool=T_FLANGE_TOOL)
# Re-check at a 10x finer resolution than the planner used.
CM_FINE = CollisionModel(DHM, cell_obstacles(), margin=0.02, T_flange_tool=T_FLANGE_TOOL, resolution=0.002)
Q_MEAS = measurement_joints(DHM)


def plan(seed, **kw):
    return rrt_connect(CM, Q_PARK, Q_MEAS, LIM, np.random.default_rng(seed), **kw)


def test_direct_segment_blocked_so_the_planner_must_go_around():
    assert not CM.segment_free(Q_PARK, Q_MEAS)[0]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_path_connects_start_and_goal_inside_limits_and_is_free_at_finer_resolution(seed):
    res = plan(seed)
    assert res.ok, res.reason
    np.testing.assert_array_equal(res.path[0], Q_PARK)
    np.testing.assert_array_equal(res.path[-1], Q_MEAS)
    assert np.all(res.path >= LIM[:, 0]) and np.all(res.path <= LIM[:, 1])
    assert np.all(np.linalg.norm(np.diff(res.path, axis=0), axis=1) <= 0.3 + 1e-12)  # step size
    assert CM_FINE.path_free(res.path)[0]


def test_same_seed_same_path_different_seed_different_path():
    a, b, c = plan(7), plan(7), plan(8)
    assert a.ok and b.ok and c.ok
    np.testing.assert_array_equal(a.path, b.path)
    assert a.iterations == b.iterations
    assert a.path.shape != c.path.shape or not np.array_equal(a.path, c.path)
    s1 = shortcut(CM, a.path, np.random.default_rng(7))
    s2 = shortcut(CM, b.path, np.random.default_rng(7))
    np.testing.assert_array_equal(s1, s2)


def test_direct_segment_free_returns_two_waypoints_without_sampling():
    q1 = Q_MEAS + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    res = rrt_connect(CM, Q_MEAS, q1, LIM, np.random.default_rng(0))
    assert res.ok and res.iterations == 0 and len(res.path) == 2


def test_start_or_goal_in_collision_or_outside_limits_fails_with_a_clear_reason():
    q_hit = Q_PARK.copy()
    q_hit[0] = -2.2  # arm inside the fixture wall
    r = rrt_connect(CM, q_hit, Q_MEAS, LIM, np.random.default_rng(0))
    assert not r.ok and r.path is None and r.reason.startswith("start in collision") and "fixture" in r.reason
    r = rrt_connect(CM, Q_MEAS, q_hit, LIM, np.random.default_rng(0))
    assert not r.ok and r.reason.startswith("goal in collision")
    q_out = Q_PARK.copy()
    q_out[2] = 3.5  # elbow beyond the sim's +-pi
    r = rrt_connect(CM, q_out, Q_MEAS, LIM, np.random.default_rng(0))
    assert not r.ok and "outside joint limits" in r.reason
    with pytest.raises(ValueError):
        rrt_connect(CM, Q_PARK[:5], Q_MEAS, LIM, np.random.default_rng(0))


def test_blocked_case_fails_cleanly_within_the_iteration_budget():
    """Limits = the bounding box of start and goal (+-0.01 rad): shoulder and elbow
    can barely move, so the arm cannot lift over the wall or pull in past it."""
    lim = np.column_stack([np.minimum(Q_PARK, Q_MEAS) - 0.01, np.maximum(Q_PARK, Q_MEAS) + 0.01])
    r = rrt_connect(CM, Q_PARK, Q_MEAS, lim, np.random.default_rng(0), max_iters=200)
    assert not r.ok and r.path is None and r.iterations == 200
    assert r.reason.startswith("no path within 200 iterations")


def test_time_budget_stops_the_search():
    r = plan(0, max_time=0.0)
    assert not r.ok and r.reason.startswith("time budget") and r.iterations == 0


@pytest.mark.parametrize("seed", range(6))
def test_shortcutting_never_introduces_a_collision_and_never_lengthens(seed):
    res = plan(seed)
    rng = np.random.default_rng(seed)
    short = shortcut(CM, res.path, rng)
    np.testing.assert_array_equal(short[0], res.path[0])
    np.testing.assert_array_equal(short[-1], res.path[-1])
    assert path_length(short) <= path_length(res.path) + 1e-12
    assert len(short) <= len(res.path)
    assert CM_FINE.path_free(short)[0]


def test_path_length():
    assert path_length([[0] * 6, [3, 4, 0, 0, 0, 0], [3, 4, 0, 0, 0, 1]]) == pytest.approx(6.0)
