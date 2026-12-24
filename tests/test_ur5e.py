"""Tests for core/ur5e.py: FK (2a), IK (2b), Jacobian and singularities (2c)."""

import numpy as np
import pytest

from core.transforms import Pose, pose_error, rotvec_to_matrix, matrix_to_rotvec
from core.ur5e import (
    JOINT_LIMITS, UnreachableError, fk, fk_frames, ik_all, ik_closest, jacobian,
    near_singularities, singularity_margins, wrap_angle,
)

RNG_SEED = 2

# =============================================================================
# 2a: forward kinematics
# =============================================================================

D1, A2, A3, D4, D5, D6 = 0.1625, -0.425, -0.3922, 0.1333, 0.0997, 0.0996


def test_fk_returns_named_pose():
    T = fk(np.zeros(6))
    assert (T.parent, T.child) == ("base", "flange")


def test_fk_zero_configuration_matches_hand_computation():
    # q = 0: arm stretched along base -x, wrist offsets along -y, flange z along -y.
    T = fk(np.zeros(6))
    np.testing.assert_allclose(T.t, [A2 + A3, -(D4 + D6), D1 - D5], atol=1e-12)
    np.testing.assert_allclose(T.R, [[1, 0, 0], [0, 0, -1], [0, 1, 0]], atol=1e-12)


def test_fk_arm_straight_up():
    # Shoulder lift -90° and wrist 1 -90°: upper arm and forearm point straight up.
    T = fk([0, -np.pi / 2, 0, -np.pi / 2, 0, 0])
    np.testing.assert_allclose(T.t, [0.0, -(D4 + D6), D1 - A2 - A3 + D5], atol=1e-12)


def test_fk_joint1_rotates_whole_arm_about_base_z():
    rng = np.random.default_rng(RNG_SEED)
    q = rng.uniform(-np.pi, np.pi, 6)
    q_rot = q.copy()
    q_rot[0] += 0.7
    Rz = rotvec_to_matrix([0, 0, 0.7])
    T, T_rot = fk(q), fk(q_rot)
    np.testing.assert_allclose(T_rot.t, Rz @ T.t, atol=1e-12)
    np.testing.assert_allclose(T_rot.R, Rz @ T.R, atol=1e-12)


def test_fk_with_tool_composes_on_flange():
    T_flange_tool = Pose(np.eye(3), [0, 0, 0.15], "flange", "tool")
    q = [0.1, -1.2, 1.0, -0.5, 0.3, 0.2]
    T_base_tool = fk(q, T_flange_tool=T_flange_tool)
    assert (T_base_tool.parent, T_base_tool.child) == ("base", "tool")
    T_base_flange = fk(q)
    np.testing.assert_allclose(T_base_tool.t, T_base_flange.t + 0.15 * T_base_flange.R[:, 2], atol=1e-12)


def test_fk_tool_with_wrong_parent_raises():
    T_camera_tool = Pose(np.eye(3), [0, 0, 0.1], "camera", "tool")
    with pytest.raises(ValueError, match="frame mismatch"):
        fk(np.zeros(6), T_flange_tool=T_camera_tool)


def test_fk_frames_has_seven_frames_and_ends_at_flange():
    q = [0.3, -1.0, 1.2, 0.4, 0.7, -0.9]
    F = fk_frames(q)
    assert len(F) == 7
    np.testing.assert_allclose(F[0], np.eye(4))
    np.testing.assert_allclose(F[-1], fk(q).as_matrix(), atol=1e-15)


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((6, 1)), [0, 0, np.nan, 0, 0, 0]])
def test_fk_rejects_bad_joint_vectors(bad):
    with pytest.raises(ValueError):
        fk(bad)


# =============================================================================
# 2b: analytical inverse kinematics
# =============================================================================

# A generic, comfortable pose: far from every singularity, all 8 branches exist.
Q_GENERIC = np.array([0.3, -1.2, 1.4, -1.0, 1.2, 0.5])


def _assert_all_reach(Q, T, tol=1e-9):
    for q in Q:
        dt, dr = pose_error(fk(q), T)
        assert dt < tol and dr < tol, (q, dt, dr)


def test_ik_generic_pose_has_8_distinct_solutions_that_all_reach_it():
    T = fk(Q_GENERIC)
    Q, notes = ik_all(T)
    assert Q.shape == (8, 6), notes
    _assert_all_reach(Q, T)
    # distinct: every pair differs by more than rounding in at least one joint
    for i in range(8):
        for j in range(i + 1, 8):
            assert np.max(np.abs(wrap_angle(Q[i] - Q[j]))) > 1e-6


def test_ik_round_trip_random_configurations():
    """FK∘IK: for random q, every solution reaches fk(q) and q itself is among them."""
    rng = np.random.default_rng(RNG_SEED)
    worst_t = worst_r = 0.0
    for _ in range(1000):
        q = rng.uniform(-np.pi, np.pi, 6)
        T = fk(q)
        Q, notes = ik_all(T)
        assert len(Q) >= 1, notes
        for s in Q:
            dt, dr = pose_error(fk(s), T)
            worst_t, worst_r = max(worst_t, dt), max(worst_r, dr)
        assert np.min(np.max(np.abs(wrap_angle(Q - q)), axis=1)) < 1e-7
    assert worst_t < 1e-9 and worst_r < 1e-9


def test_ik_solutions_are_wrapped():
    Q, _ = ik_all(fk(Q_GENERIC))
    assert np.all(Q >= -np.pi) and np.all(Q < np.pi)


def test_ik_closest_returns_current_joints_for_current_pose():
    # Includes joints beyond ±π: the robot really is at 3.5 rad, not at -2.78.
    q = np.array([3.5, -1.2, 1.4, -1.0, 1.2, -5.0])
    np.testing.assert_allclose(ik_closest(fk(q), q), q, atol=1e-9)


def test_ik_closest_small_move_gives_small_joint_change():
    q_now = Q_GENERIC
    q_goal = Q_GENERIC + np.array([0.01, -0.02, 0.015, 0.01, -0.01, 0.02])
    np.testing.assert_allclose(ik_closest(fk(q_goal), q_now), q_goal, atol=1e-9)


def test_ik_closest_does_not_unwind_across_pi():
    # Joint 1 at 3.10 rad, target 3.20 rad (wrapped: -3.083). Must move +0.1, not -6.18.
    q_now = Q_GENERIC.copy(); q_now[0] = 3.10
    q_goal = Q_GENERIC.copy(); q_goal[0] = 3.20
    q = ik_closest(fk(q_goal), q_now)
    assert q[0] == pytest.approx(3.20, abs=1e-9)


def test_ik_closest_respects_joint_limits_when_unwrapping():
    # Wrist 3 at 6.25 rad, target +0.1 rad further: 6.35 is past the +2π limit.
    # The same branch would need unwinding wrist 3 by -6.18 rad; the closest
    # allowed solution is another IK branch with a much smaller max joint move.
    q_now = Q_GENERIC.copy(); q_now[5] = 6.25
    q_goal = q_now.copy(); q_goal[5] = 6.35
    T = fk(q_goal)
    q = ik_closest(T, q_now)
    assert np.all(q >= JOINT_LIMITS[:, 0]) and np.all(q <= JOINT_LIMITS[:, 1])
    assert pose_error(fk(q), T)[0] < 1e-9 and pose_error(fk(q), T)[1] < 1e-9
    assert np.max(np.abs(q - q_now)) < np.pi + 1e-9  # far less than unwinding 6.18 rad


def test_ik_closest_with_tool():
    T_flange_tool = Pose(rotvec_to_matrix([0.1, 0.0, 0.3]), [0.01, 0.02, 0.18], "flange", "tool")
    T_base_tool = fk(Q_GENERIC, T_flange_tool=T_flange_tool)
    q = ik_closest(T_base_tool, Q_GENERIC + 0.05, T_flange_tool=T_flange_tool)
    np.testing.assert_allclose(q, Q_GENERIC, atol=1e-9)


def test_ik_rejects_wrong_frames():
    T = fk(Q_GENERIC)
    T_base_tool = Pose(T.R, T.t, "base", "tool")
    with pytest.raises(ValueError, match="T_base_flange"):
        ik_all(T_base_tool)


def test_ik_out_of_reach_raises_with_reason():
    T = Pose(np.eye(3), [1.5, 0.3, 0.4], "base", "flange")  # max reach is ~0.85 m
    Q, notes = ik_all(T)
    assert len(Q) == 0 and any("θ3" in n for n in notes)
    with pytest.raises(UnreachableError, match="θ3"):
        ik_closest(T, Q_GENERIC)


def test_ik_inside_shoulder_cylinder_raises_with_reason():
    # Flange pointing down with the wrist centre right above the base axis: the
    # wrist centre can never come closer than d4 to the joint-1 axis.
    R_down = np.diag([1.0, -1.0, -1.0])
    T = Pose(R_down, [0.0, 0.05, 0.5], "base", "flange")
    Q, notes = ik_all(T)
    assert len(Q) == 0 and any("cylinder" in n for n in notes)


def test_ik_wrist_singularity_keeps_current_theta6():
    # θ5 = 0: joint 4 and 6 axes are aligned, only θ4 + θ6 is fixed by the pose.
    q = np.array([0.3, -1.2, 1.4, -1.0, 0.0, 0.5])
    T = fk(q)
    Q, notes = ik_all(T, q6_free=0.5)
    assert any("wrist singularity" in n for n in notes)
    # Only the θ1 branch of q has a singular wrist (one θ5, 2 elbows); the other
    # shoulder branch has θ5 = ±2.71 rad, a regular wrist (4 solutions): 2 + 4.
    assert len(Q) == 6
    _assert_all_reach(Q, T)
    q_now = q.copy(); q_now[3] += 0.2; q_now[5] -= 0.2  # same pose, other split of θ4+θ6
    q_sol = ik_closest(T, q_now)
    assert q_sol[5] == pytest.approx(q_now[5], abs=1e-9)  # wrist 3 does not move
    assert pose_error(fk(q_sol), T)[0] < 1e-9


def test_ik_elbow_singularity_arm_stretched():
    # θ3 = 0: elbow up and elbow down coincide (arm fully stretched).
    q = np.array([0.3, -1.2, 0.0, -1.0, 1.2, 0.5])
    T = fk(q)
    Q, notes = ik_all(T)
    assert 1 <= len(Q) < 8
    _assert_all_reach(Q, T, tol=1e-6)  # acos near ±1 loses ~sqrt(eps) of accuracy


def _shoulder_singular_q():
    """A q with ρ = a2·c2 + a3·c23 + d5·s234 = 0 (wrist point in the joint-1 plane)."""
    q2, q3 = -np.pi / 2 - 0.3, 0.626
    s234 = -(A2 * np.cos(q2) + A3 * np.cos(q2 + q3)) / D5
    q4 = np.arcsin(s234) - q2 - q3
    return np.array([0.4, q2, q3, q4, 1.0, 0.3])


def test_ik_shoulder_singularity_still_round_trips():
    q = _shoulder_singular_q()
    T = fk(q)
    Q, notes = ik_all(T)
    assert len(Q) >= 1, notes
    _assert_all_reach(Q, T, tol=1e-6)
    np.testing.assert_allclose(ik_closest(T, q), q, atol=1e-6)


# =============================================================================
# 2c: geometric Jacobian (flange, base frame) and singularities
# =============================================================================

def _numeric_jacobian(q, h=1e-6):
    """Central finite differences of FK. Angular part from the rotation vector of
    R(q+h)·R(q-h)^T: a rotation expressed in the BASE frame (left-multiplied)."""
    J = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6); dq[i] = h
        Tp, Tm = fk(q + dq), fk(q - dq)
        J[:3, i] = (Tp.t - Tm.t) / (2 * h)
        J[3:, i] = matrix_to_rotvec(Tp.R @ Tm.R.T) / (2 * h)
    return J


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(RNG_SEED)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        np.testing.assert_allclose(jacobian(q), _numeric_jacobian(q), atol=1e-8)


def test_jacobian_is_in_base_frame_not_flange_frame():
    # Joint 1 turns about base z: its angular column is exactly (0, 0, 1) in base.
    J = jacobian(Q_GENERIC)
    np.testing.assert_allclose(J[3:, 0], [0, 0, 1], atol=1e-15)
    # Joint 6 turns about the flange z axis, which in base is the 3rd column of R.
    np.testing.assert_allclose(J[3:, 5], fk(Q_GENERIC).R[:, 2], atol=1e-15)
    # Joint 6 does not move the flange origin (it lies on the joint-6 axis).
    np.testing.assert_allclose(J[:3, 5], 0, atol=1e-15)


def test_jacobian_predicts_small_motion():
    dq = 1e-5 * np.array([1.0, -2.0, 0.5, 1.5, -1.0, 2.0])
    twist = jacobian(Q_GENERIC) @ dq
    T0, T1 = fk(Q_GENERIC), fk(Q_GENERIC + dq)
    np.testing.assert_allclose(T1.t - T0.t, twist[:3], atol=1e-9)
    np.testing.assert_allclose(matrix_to_rotvec(T1.R @ T0.R.T), twist[3:], atol=1e-9)


def test_det_jacobian_matches_closed_form_singularity_product():
    """|det J| = |a2·a3| · |sin θ3| · |sin θ5| · |ρ|: the three margins ARE the singularities."""
    rng = np.random.default_rng(RNG_SEED)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        m = singularity_margins(q)
        expected = abs(A2 * A3) * m["elbow"] * m["wrist"] * m["shoulder"]
        assert abs(np.linalg.det(jacobian(q))) == pytest.approx(expected, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("name, q", [
    ("elbow", np.array([0.3, -1.2, 0.0, -1.0, 1.2, 0.5])),
    ("wrist", np.array([0.3, -1.2, 1.4, -1.0, 0.0, 0.5])),
    ("shoulder", _shoulder_singular_q()),
])
def test_each_singularity_drops_jacobian_rank(name, q):
    m = singularity_margins(q)
    assert m[name] < 1e-9
    sv = np.linalg.svd(jacobian(q), compute_uv=False)
    assert sv[-1] < 1e-9  # one Cartesian direction can no longer be produced
    assert near_singularities(q) == [name]


def test_shoulder_singularity_loses_sideways_direction():
    # At ρ = 0 no joint moves the wrist point along the joint-2 axis z1. The
    # flange is d6 away, so test with the wrist point: use J at frame 5.
    q = _shoulder_singular_q()
    F = fk_frames(q)
    z1, p5 = F[1][:3, 2], F[5][:3, 3]
    for i in range(6):
        z, p = F[i][:3, 2], F[i][:3, 3]
        assert abs(np.dot(np.cross(z, p5 - p), z1)) < 1e-9


def test_generic_pose_is_not_near_any_singularity():
    assert near_singularities(Q_GENERIC) == []
    assert np.linalg.svd(jacobian(Q_GENERIC), compute_uv=False)[-1] > 0.05


def test_near_singularity_threshold():
    q = Q_GENERIC.copy(); q[4] = np.radians(3)  # wrist 3° from singular
    assert near_singularities(q) == ["wrist"]
    assert near_singularities(q, thresholds={"shoulder": 0.0, "elbow": 0.0, "wrist": 0.01}) == []
