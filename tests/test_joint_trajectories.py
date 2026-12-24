"""Multi-joint: sync (straight line, same T), re-target from a moving state, the step-10 waypoint helper.

Limits are checked on dense samples per joint; the straight-line property is
checked geometrically (distance of every sample from the joint-space line);
continuity of a chained trajectory is checked by finite differences across
segment boundaries.
"""

import numpy as np
import pytest

from trajectories.profiles import Profile1D

from control.static_guidance import correct_path, teach_path
from sim.cell import T_BASE_PARTREF, T_FLANGE_TOOL, measurement_joints, random_part_pose, taught_waypoints_in_base
from sim.scene import MENAGERIE_JOINT_LIMITS, MENAGERIE_UR5E_DH
from trajectories.joint import (UR5E_LIMITS, JointLimits, JointTrajectory, line, min_durations, retarget, sample_fixed_rate,
                                waypoints)

L = UR5E_LIMITS
TOL = 1e-9


def assert_within_limits(traj, limits=L, jerk=True, start_qd=None):
    t = np.linspace(0, traj.duration, 50001)
    q, qd, qdd, qddd = traj.sample(t)
    v_cap = limits.v if start_qd is None else np.maximum(limits.v, np.abs(start_qd))
    assert np.all(np.max(np.abs(qd), axis=0) <= v_cap * (1 + TOL) + TOL)
    assert np.all(np.max(np.abs(qdd), axis=0) <= limits.a * (1 + TOL) + TOL)
    if jerk:
        assert np.all(np.max(np.abs(qddd), axis=0) <= limits.j * (1 + TOL) + TOL)
    return t, q, qd, qdd


# Written here on purpose (not imported): UR5e e-Series datasheet, and
# ur_description config/ur5e/joint_limits.yaml (max_velocity: pi rad/s for all
# six joints). NOT the UR3e's 180/180/180/360/360/360 deg/s.
UR5E_DATASHEET_MAX_SPEED_DEG_S = np.array([180.0, 180.0, 180.0, 180.0, 180.0, 180.0])


def test_ur5e_limits_are_half_the_datasheet_speeds():
    np.testing.assert_allclose(L.v, 0.5 * np.radians(UR5E_DATASHEET_MAX_SPEED_DEG_S))
    assert np.all(L.a > 0) and np.all(L.j > 0)


def test_fixed_rate_last_sample_never_before_the_end():
    # T / dt = 431.000000000125: within the 1e-9 tolerance, so no extra cycle,
    # but n * dt alone would be just BEFORE T.
    T = 3.448000000001
    traj = JointTrajectory((Profile1D(0.0, 0.0, 0.5, ((T, 0.0, 0.0),)),))
    t, q, _, _ = sample_fixed_rate(traj, 0.008)
    assert len(t) == 432 and t[-1] >= T
    assert q[-1, 0] == 0.5


@pytest.mark.parametrize("kind", ["scurve", "trapezoid"])
def test_line_sync_straight_and_within_limits(kind):
    rng = np.random.default_rng(1)
    for _ in range(20):
        q0, q1 = rng.uniform(-3, 3, 6), rng.uniform(-3, 3, 6)
        traj = line(q0, q1, kind=kind)
        # every joint ends at the same time T, exactly on the target
        assert all(p.duration == pytest.approx(traj.duration, abs=1e-12) for p in traj.profiles)
        qe = traj.sample(traj.duration)[0][0]
        np.testing.assert_array_equal(qe, q1)
        # T is the slowest single joint's time (or slightly more if another joint is a/j-bound)
        assert traj.duration >= min_durations(q0, q1, kind=kind).max() - 1e-9
        t, q, qd, qdd = assert_within_limits(traj, jerk=(kind == "scurve"))
        # straight in joint space: q(t) - q0 parallel to dq at every sample
        dq = q1 - q0
        s = (q - q0) @ dq / (dq @ dq)
        assert np.max(np.linalg.norm(q - q0 - np.outer(s, dq), axis=1)) < 1e-9
        assert np.all(np.diff(s) >= -1e-12)  # monotone: no back-and-forth


def test_line_duration_equals_slowest_joint_when_same_limit_binds():
    # Only joint 0 moves far; the others move a little: joint 0 sets T exactly.
    q0 = np.zeros(6)
    q1 = np.array([2.0, 0.1, -0.2, 0.3, 0.0, 0.05])
    traj = line(q0, q1)
    assert traj.duration == pytest.approx(min_durations(q0, q1)[0], rel=1e-12)


def test_line_zero_move_and_single_joint():
    q = np.linspace(-1, 1, 6)
    assert line(q, q).duration == 0.0
    q1 = q.copy()
    q1[4] += 1e-6  # tiny move of one joint
    traj = line(q, q1)
    assert traj.duration > 0 and np.array_equal(traj.sample(traj.duration)[0][0], q1)
    assert_within_limits(traj)


def test_retarget_mid_motion_reaches_new_target_within_limits():
    q0, q1 = np.zeros(6), np.radians([60, -40, 50, 30, -90, 120])
    first = line(q0, q1, kind="trapezoid")
    t_switch = 0.4 * first.duration
    q, qd, qdd, _ = first.sample(t_switch)
    q, qd = q[0], qd[0]
    assert np.linalg.norm(qd) > 0.1  # really moving
    q_new = np.radians([20, -60, 10, 60, -30, 90])  # some joints must reverse
    traj = retarget(q, qd, q_new, joint_limits=MENAGERIE_JOINT_LIMITS)
    # continuity at the switch: same position and velocity
    qs, qds, _, _ = traj.sample(0.0)
    np.testing.assert_allclose(qs[0], q, atol=1e-12)
    np.testing.assert_allclose(qds[0], qd, atol=1e-12)
    # all joints arrive together, at rest, exactly on target
    assert all(p.duration == pytest.approx(traj.duration, abs=1e-12) for p in traj.profiles)
    qe, qde, _, _ = traj.sample(traj.duration)
    np.testing.assert_array_equal(qe[0], q_new)
    assert np.all(qde == 0)
    assert_within_limits(traj, jerk=False)
    # independent: integrate the sampled acceleration twice and land on the target
    t = np.linspace(0, traj.duration, 200001)
    _, _, a, _ = traj.sample(t)
    dt = t[1] - t[0]
    v = qd + np.concatenate([np.zeros((1, 6)), np.cumsum((a[1:] + a[:-1]) / 2 * dt, axis=0)])
    x = q + np.sum((v[1:] + v[:-1]) / 2 * dt, axis=0)
    np.testing.assert_allclose(v[-1], 0.0, atol=1e-3)
    np.testing.assert_allclose(x, q_new, atol=1e-4)


def test_retarget_away_velocity_brakes_then_returns():
    q = np.zeros(6)
    qd = np.array([0.5, 0, 0, 0, 0, 0])  # moving +, target is -
    traj = retarget(q, qd, np.array([-0.2, 0, 0, 0, 0, 0]))
    t = np.linspace(0, traj.duration, 20001)
    x = traj.sample(t)[0][:, 0]
    assert x.max() == pytest.approx(0.5**2 / (2 * L.a[0]), abs=1e-6)  # brakes at a_max first
    assert x[-1] == -0.2


def test_retarget_refuses_overshoot_past_joint_limit():
    lim = MENAGERIE_JOINT_LIMITS.copy()
    q = np.zeros(6)
    q[2] = np.pi - 0.05  # elbow 0.05 rad below its +pi limit, moving + fast
    qd = np.zeros(6)
    qd[2] = L.v[2]
    with pytest.raises(ValueError, match="joint 2"):
        retarget(q, qd, q, joint_limits=lim)  # braking needs v^2/2a = 0.31 rad


def test_retarget_from_rest_equals_independent_trapezoids_stretched():
    q0, q1 = np.zeros(6), np.radians([10, 20, 30, 40, 50, 60])
    traj = retarget(q0, np.zeros(6), q1)
    assert traj.duration == pytest.approx(min_durations(q0, q1, kind="trapezoid").max(), rel=1e-12)


def test_waypoints_chain_stops_at_each_waypoint_and_is_continuous():
    rng = np.random.default_rng(2)
    q_cur = rng.uniform(-1, 1, 6)
    q_path = rng.uniform(-1, 1, (4, 6))
    traj = waypoints(q_cur, q_path)
    assert traj.duration == pytest.approx(sum(p.duration for p in traj.parts))
    starts = np.cumsum([0] + [p.duration for p in traj.parts])
    for k, tk in enumerate(starts[1:]):
        q, qd, qdd, _ = traj.sample(tk)
        np.testing.assert_allclose(q[0], q_path[k], atol=1e-12)
        assert np.all(np.abs(qd) < 1e-12) and np.all(np.abs(qdd) < 1e-12)
    # dense: limits, and continuity of q, qd, qdd across the boundaries
    t = np.linspace(0, traj.duration, 200001)
    q, qd, qdd, qddd = traj.sample(t)
    dt = t[1] - t[0]
    assert np.all(np.abs(np.diff(q, axis=0)) <= L.v * dt * (1 + 1e-6))
    assert np.all(np.abs(np.diff(qd, axis=0)) <= L.a * dt * (1 + 1e-6))
    assert np.all(np.abs(np.diff(qdd, axis=0)) <= L.j * dt * (1 + 1e-6))
    with pytest.raises(ValueError):
        waypoints(q_cur, [])


@pytest.mark.parametrize("dt", [0.008, 0.002])
def test_fixed_rate_sampling_ends_exactly_on_target(dt):
    traj = waypoints(np.zeros(6), [np.full(6, 0.3), np.full(6, -0.1)])
    t, q, qd, qdd = sample_fixed_rate(traj, dt)
    assert t[1] - t[0] == pytest.approx(dt) and t[-1] >= traj.duration - 1e-12
    assert t[-1] - traj.duration < dt
    np.testing.assert_array_equal(q[-1], np.full(6, -0.1))
    # what the robot receives each cycle never steps further than v_max * dt
    assert np.all(np.abs(np.diff(q, axis=0)) <= L.v * dt * (1 + 1e-9))


def test_plugs_into_step4_corrected_path():
    """correct_path (step 4) -> waypoints -> 8 ms samples, all inside sim joint limits."""
    rng = np.random.default_rng(3)
    q_meas = measurement_joints(MENAGERIE_UR5E_DH)
    taught = teach_path(T_BASE_PARTREF, taught_waypoints_in_base())
    res = correct_path(random_part_pose(rng), taught, q_meas, dh=MENAGERIE_UR5E_DH,
                       joint_limits=MENAGERIE_JOINT_LIMITS, T_flange_tool=T_FLANGE_TOOL)
    assert res.accepted, res.reason
    traj = waypoints(q_meas, res.q_path)
    t, q, qd, qdd = sample_fixed_rate(traj, 0.008)
    assert np.all(q >= MENAGERIE_JOINT_LIMITS[:, 0]) and np.all(q <= MENAGERIE_JOINT_LIMITS[:, 1])
    np.testing.assert_array_equal(q[-1], res.q_path[-1])
    assert_within_limits(traj)


def test_custom_limits_are_respected():
    lim = JointLimits(v=np.full(6, 0.2), a=np.full(6, 0.5), j=np.full(6, 2.0))
    traj = line(np.zeros(6), np.linspace(-1, 1, 6), lim)
    assert_within_limits(traj, lim)
