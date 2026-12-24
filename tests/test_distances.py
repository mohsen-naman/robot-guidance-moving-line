"""Tests for sub-step 1d: angle between orientations, pose error, SLERP."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from core.transforms import (
    Pose,
    pose_error,
    pose_interpolate,
    quat_angle,
    quat_slerp,
    quat_to_matrix,
    quat_xyzw_to_wxyz,
    rotation_angle,
    rotvec_to_quat,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def qz(deg):
    return rotvec_to_quat([0.0, 0.0, np.deg2rad(deg)])


def same_rotation(q1, q2, atol=1e-9):
    return np.allclose(q1, q2, atol=atol) or np.allclose(q1, -q2, atol=atol)


# --- angle -------------------------------------------------------------------

@pytest.mark.parametrize("deg", [0, 1e-7, 1, 45, 90, 179, 180])
def test_angle_known_values(deg):
    assert np.isclose(quat_angle(IDENTITY, qz(deg)), np.deg2rad(deg), atol=1e-12)


def test_angle_is_short_way_and_sign_free():
    # 270° about z is 90° the other way round.
    assert np.isclose(quat_angle(IDENTITY, qz(270)), np.pi / 2)
    q = qz(40)
    assert quat_angle(q, -q) == 0.0
    assert np.isclose(quat_angle(IDENTITY, -q), np.deg2rad(40))


def test_angle_of_identical_orientations_is_exactly_tiny():
    """atan2 keeps 1e-16 rounding as ~1e-16 rad (acos would give ~1e-8)."""
    rng = np.random.default_rng(0)
    for q in Rotation.random(200, random_state=rng).as_quat():
        q = quat_xyzw_to_wxyz(q)
        assert quat_angle(q, q) < 1e-14


def test_angle_agrees_with_scipy():
    rng = np.random.default_rng(1)
    A = Rotation.random(500, random_state=rng)
    B = Rotation.random(500, random_state=rng)
    for a, b in zip(A, B):
        expected = (a.inv() * b).magnitude()
        assert np.isclose(rotation_angle(a.as_matrix(), b.as_matrix()), expected, atol=1e-9)


def test_angle_is_frame_invariant():
    """Rotating both orientations by the same C does not change their distance."""
    rng = np.random.default_rng(2)
    a, b, c = (Rotation.random(random_state=rng).as_matrix() for _ in range(3))
    assert np.isclose(rotation_angle(a, b), rotation_angle(c @ a, c @ b), atol=1e-12)


# --- pose error --------------------------------------------------------------

def test_pose_error_known_value():
    T_ref = Pose(np.eye(3), [1.0, 0.0, 0.0], "base", "part")
    T_meas = Pose(quat_to_matrix(qz(2)), [1.003, 0.004, 0.0], "base", "part")
    dt, dr = pose_error(T_meas, T_ref)
    assert np.isclose(dt, 0.005)          # 3-4-5 triangle, in metres
    assert np.isclose(dr, np.deg2rad(2))


def test_pose_error_rejects_different_frames():
    with pytest.raises(ValueError):
        pose_error(Pose.identity("base"), Pose(np.eye(3), np.zeros(3), "camera", "base"))


# --- SLERP -------------------------------------------------------------------

def test_slerp_endpoints():
    q0, q1 = qz(10), rotvec_to_quat([0.3, -0.2, 1.0])
    assert same_rotation(quat_slerp(q0, q1, 0.0), q0)
    assert same_rotation(quat_slerp(q0, q1, 1.0), q1)


def test_slerp_midpoint():
    assert same_rotation(quat_slerp(IDENTITY, qz(90), 0.5), qz(45))


def test_slerp_takes_shortest_path_q_vs_minus_q():
    """q1 and -q1 are the same target: the path must be the same (45°, not 225°)."""
    mid_pos = quat_slerp(IDENTITY, qz(90), 0.5)
    mid_neg = quat_slerp(IDENTITY, -qz(90), 0.5)
    assert same_rotation(mid_pos, mid_neg)
    assert np.isclose(quat_angle(IDENTITY, mid_neg), np.deg2rad(45))


def test_slerp_short_way_across_180():
    """From +170° to -170° about z is a 20° move through 180°, not 340° back."""
    mid = quat_slerp(qz(170), qz(-170), 0.5)
    assert same_rotation(mid, qz(180))


def test_slerp_constant_angular_speed():
    q0, q1 = qz(0), rotvec_to_quat([0.5, 1.0, -0.7])
    total = quat_angle(q0, q1)
    for s in np.linspace(0, 1, 11):
        assert np.isclose(quat_angle(q0, quat_slerp(q0, q1, s)), s * total, atol=1e-12)


def test_slerp_tiny_angle_is_stable():
    q1 = rotvec_to_quat([1e-12, 0.0, 0.0])
    q = quat_slerp(IDENTITY, q1, 0.5)
    assert np.all(np.isfinite(q)) and np.isclose(np.linalg.norm(q), 1.0)


def test_slerp_agrees_with_scipy():
    rng = np.random.default_rng(3)
    rots = Rotation.random(2, random_state=rng)
    q0, q1 = (quat_xyzw_to_wxyz(r.as_quat()) for r in rots)
    ref = Slerp([0, 1], rots)
    for s in np.linspace(0, 1, 7):
        assert same_rotation(quat_slerp(q0, q1, s), quat_xyzw_to_wxyz(ref(s).as_quat()))


def test_slerp_rejects_s_out_of_range():
    with pytest.raises(ValueError):
        quat_slerp(IDENTITY, qz(10), 1.5)


def test_pose_interpolate_midpoint():
    T0 = Pose(np.eye(3), [0.0, 0.0, 0.0], "base", "tool")
    T1 = Pose(quat_to_matrix(qz(90)), [0.2, 0.4, 0.0], "base", "tool")
    Tm = pose_interpolate(T0, T1, 0.5)
    assert np.allclose(Tm.t, [0.1, 0.2, 0.0])
    assert np.isclose(rotation_angle(Tm.R, quat_to_matrix(qz(45))), 0.0, atol=1e-12)
    assert (Tm.parent, Tm.child) == ("base", "tool")
    with pytest.raises(ValueError):
        pose_interpolate(T0, Pose(np.eye(3), np.zeros(3), "base", "camera"), 0.5)


def test_mean_pose_recovers_truth_from_noisy_shots_and_checks_frames():
    from core.transforms import mean_pose, rotvec_to_matrix
    rng = np.random.default_rng(1)
    T = Pose(rotvec_to_matrix([0.1, 0.2, 0.3]), [0.5, 0.1, 0.04], "base", "part")
    shots = [Pose(rotvec_to_matrix(rng.normal(0, 0.01, 3)) @ T.R, T.t + rng.normal(0, 1e-3, 3), "base", "part")
             for _ in range(400)]
    dt, dr = pose_error(mean_pose(shots), T)
    assert dt < 2e-4 and dr < 2e-3
    assert max(pose_error(mean_pose([T]), T)) < 1e-12
    with pytest.raises(ValueError, match="different frames"):
        mean_pose([T, Pose(T.R, T.t, "base", "tool")])
    with pytest.raises(ValueError):
        mean_pose([])
