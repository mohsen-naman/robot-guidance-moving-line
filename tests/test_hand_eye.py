"""Tests for calib/hand_eye.py: AX = XB eye-in-hand calibration."""

import numpy as np
import pytest

from core.transforms import Pose, pose_error, rotvec_to_matrix
from core.ur5e import fk
from calib.hand_eye import (DegenerateCalibrationError, calibrate_eye_in_hand,
                            hand_eye_residuals, holdout_check, plan_calibration_joints,
                            relative_motions, robot_poses)
from sim.camera import SimCamera

T_FLANGE_CAMERA = Pose(rotvec_to_matrix([0.05, -0.1, 1.5]), [0.03, -0.07, 0.05], "flange", "camera")
T_BASE_TARGET = Pose(rotvec_to_matrix([0.0, 0.0, 0.3]), [0.5, -0.1, 0.0], "base", "target")
Q_HOME = np.array([-0.3, -1.6, 1.6, -1.6, -1.57, 0.0])


def collect(n=12, spread=np.radians(30), sigma_t=0.0, sigma_r=0.0, seed=0, X=T_FLANGE_CAMERA):
    rng = np.random.default_rng(seed)
    Q = plan_calibration_joints(T_BASE_TARGET, X, n, spread, rng, Q_HOME)
    cam = SimCamera(X, T_BASE_TARGET, sigma_t, sigma_r, rng)
    T_bf = robot_poses(Q)
    return T_bf, [cam.observe(T) for T in T_bf]


# --- relative motions: order and frames (the classic bug) --------------------

def test_relative_motions_frames_and_count():
    T_bf, T_ct = collect(n=5)
    A, B = relative_motions(T_bf, T_ct)
    assert len(A) == len(B) == 10  # all pairs, 5 choose 2
    assert all((a.parent, a.child) == ("flange", "flange") for a in A)
    assert all((b.parent, b.child) == ("camera", "camera") for b in B)


def test_relative_motions_satisfy_ax_equals_xb():
    T_bf, T_ct = collect(n=6)
    X = T_FLANGE_CAMERA.as_matrix()
    for A, B in zip(*relative_motions(T_bf, T_ct)):
        np.testing.assert_allclose(A.as_matrix() @ X, X @ B.as_matrix(), atol=1e-12)


def test_wrong_order_breaks_ax_equals_xb():
    """B_ij = T_ct_i^-1 T_ct_j (wrong) is a target-frame motion: AX != XB by cm."""
    T_bf, T_ct = collect(n=4)
    X = T_FLANGE_CAMERA.as_matrix()
    A = (T_bf[0].inv() @ T_bf[1]).as_matrix()
    B_wrong = np.linalg.inv(T_ct[0].as_matrix()) @ T_ct[1].as_matrix()
    assert np.abs(A @ X - X @ B_wrong).max() > 1e-2


def test_inverted_inputs_rejected_by_frame_names():
    """T_target_camera instead of T_camera_target: the relative motion would be
    T_target_target, which still maps a frame to itself; only the names catch it."""
    T_bf, T_ct = collect(n=3)
    with pytest.raises(ValueError, match="T_camera_target"):
        relative_motions(T_bf, [T.inv() for T in T_ct])
    with pytest.raises(ValueError, match="T_base_flange"):
        relative_motions([T.inv() for T in T_bf], T_ct)


# --- solver -------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_zero_noise_recovers_X(seed):
    rng = np.random.default_rng(100 + seed)
    X = Pose(rotvec_to_matrix(rng.normal(0, 0.3, 3) + [0, 0, rng.uniform(-3, 3)]),
             rng.uniform(-0.1, 0.1, 3) + [0, 0, 0.05], "flange", "camera")
    T_bf, T_ct = collect(n=8, seed=seed, X=X)
    X_est = calibrate_eye_in_hand(T_bf, T_ct)
    assert (X_est.parent, X_est.child) == ("flange", "camera")
    dt, dr = pose_error(X_est, X)
    assert dt < 1e-9 and dr < 1e-9


def test_three_poses_is_enough_without_noise():
    T_bf, T_ct = collect(n=3, seed=3)
    dt, dr = pose_error(calibrate_eye_in_hand(T_bf, T_ct), T_FLANGE_CAMERA)
    assert dt < 1e-9 and dr < 1e-9


def test_realistic_noise_gives_sub_mm():
    T_bf, T_ct = collect(n=20, spread=np.radians(45), sigma_t=0.5e-3, sigma_r=np.radians(0.1), seed=1)
    dt, dr = pose_error(calibrate_eye_in_hand(T_bf, T_ct), T_FLANGE_CAMERA)
    assert dt < 1.0e-3 and dr < np.radians(0.1)


def test_more_poses_reduce_error():
    def median_err(n):
        errs = []
        for s in range(30):
            T_bf, T_ct = collect(n=n, sigma_t=0.5e-3, sigma_r=np.radians(0.1), seed=s)
            errs.append(pose_error(calibrate_eye_in_hand(T_bf, T_ct), T_FLANGE_CAMERA)[0])
        return np.median(errs)
    assert median_err(20) < 0.7 * median_err(4)


# --- degenerate inputs -------------------------------------------------------

def test_too_few_poses_raises():
    T_bf, T_ct = collect(n=3)
    with pytest.raises(DegenerateCalibrationError, match="at least 3"):
        calibrate_eye_in_hand(T_bf[:2], T_ct[:2])


def test_parallel_rotation_axes_raise():
    """Only wrist 3 turns: every motion is about the flange z axis."""
    cam = SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, 0.0, 0.0)
    q0 = plan_calibration_joints(T_BASE_TARGET, T_FLANGE_CAMERA, 1, 0.1, np.random.default_rng(0), Q_HOME)[0]
    T_bf = [fk(q0 + [0, 0, 0, 0, 0, a]) for a in (0.0, 0.3, 0.6, 0.9)]
    with pytest.raises(DegenerateCalibrationError, match="parallel"):
        calibrate_eye_in_hand(T_bf, [cam.observe(T) for T in T_bf])


def test_pure_translations_raise():
    cam = SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, 0.0, 0.0)
    T0 = robot_poses(plan_calibration_joints(T_BASE_TARGET, T_FLANGE_CAMERA, 1, 0.1,
                                             np.random.default_rng(0), Q_HOME))[0]
    T_bf = [Pose(T0.R, T0.t + d, "base", "flange") for d in ([0, 0, 0], [0.05, 0, 0], [0, 0.05, 0])]
    with pytest.raises(DegenerateCalibrationError, match="no rotation"):
        calibrate_eye_in_hand(T_bf, [cam.observe(T) for T in T_bf])


def test_mismatched_lengths_and_mixed_frames_raise():
    T_bf, T_ct = collect(n=4)
    with pytest.raises(ValueError, match="robot poses but"):
        calibrate_eye_in_hand(T_bf, T_ct[:3])
    mixed = T_bf[:3] + [Pose(T_bf[3].R, T_bf[3].t, "base", "tool")]
    with pytest.raises(ValueError, match="T_base_flange"):
        calibrate_eye_in_hand(mixed, T_ct)


# --- residuals and planning ---------------------------------------------------

def test_residuals_zero_without_noise_and_noise_sized_with_it():
    T_bf, T_ct = collect(n=10)
    r = hand_eye_residuals(T_bf, T_ct, calibrate_eye_in_hand(T_bf, T_ct))
    assert r["target_trans_rms"] < 1e-9 and r["axxb_rot_rms"] < 1e-9
    assert pose_error(r["T_base_target"], T_BASE_TARGET)[0] < 1e-9

    T_bf, T_ct = collect(n=15, sigma_t=0.5e-3, sigma_r=np.radians(0.1), seed=2)
    r = hand_eye_residuals(T_bf, T_ct, calibrate_eye_in_hand(T_bf, T_ct))
    # Target scatter is the camera noise: 0.5 mm/axis -> ~0.87 mm 3D rms
    assert 0.3e-3 < r["target_trans_rms"] < 3e-3


def test_residuals_flag_a_wrong_X():
    T_bf, T_ct = collect(n=10)
    X_bad = Pose(T_FLANGE_CAMERA.R, T_FLANGE_CAMERA.t + [0.005, 0, 0], "flange", "camera")
    assert hand_eye_residuals(T_bf, T_ct, X_bad)["target_trans_rms"] > 1e-3


def test_planned_views_see_target_at_distance():
    rng = np.random.default_rng(5)
    Q = plan_calibration_joints(T_BASE_TARGET, T_FLANGE_CAMERA, 6, np.radians(25), rng, Q_HOME)
    cam = SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, 0.0, 0.0)
    for T in robot_poses(Q):
        T_ct = cam.observe(T)
        assert abs(np.linalg.norm(T_ct.t) - 0.4) < 1e-9
        assert np.allclose(T_ct.t[:2], 0.0, atol=1e-9)  # target on the optical axis


# --- review round 1: near-180 deg pairs, thresholds, held-out check, planning nominal --

def _near_pi_stations(angle_deg, seed, noise=1.0):
    """5 stations; the last is rotated `angle_deg` about a generic axis from the first."""
    rng = np.random.default_rng(seed)
    cam = SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, 0.5e-3 * noise, np.radians(0.1) * noise, rng)
    Rs = [np.eye(3), rotvec_to_matrix([0.4, 0, 0]), rotvec_to_matrix([0, 0.4, 0]),
          rotvec_to_matrix([0, 0, 0.4]), rotvec_to_matrix(np.radians(angle_deg) * np.array([0.6, 0.0, 0.8]))]
    T_bf = [Pose(R, [0.4, 0.1, 0.3] + 0.05 * rng.normal(size=3), "base", "flange") for R in Rs]
    T_ct = []
    for T in T_bf:  # noise only; no behind-camera check (synthetic stations)
        Tt = cam.true_T_camera_target(T)
        T_ct.append(Pose(rotvec_to_matrix(rng.normal(0, cam.sigma_rot, 3)) @ Tt.R,
                         Tt.t + rng.normal(0, cam.sigma_trans, 3), "camera", "target"))
    return T_bf, T_ct


def test_near_180_pair_with_noise_does_not_corrupt_X():
    """Before the fix, 179.9 deg + 0.1 deg noise gave up to 366 mm / 180 deg error."""
    worst = max(pose_error(calibrate_eye_in_hand(*_near_pi_stations(179.9, s)), T_FLANGE_CAMERA)[0]
                for s in range(60))
    assert worst < 5e-3


def test_too_few_pairs_after_dropping_near_180_raises():
    T_bf, T_ct = _near_pi_stations(179.9, 0, noise=0.0)
    # Stations 0, 4, 1: pair (0, 4) at 179.9 deg is dropped, (0, 1) and (4, 1) remain: solvable.
    keep = [0, 4, 1]
    X = calibrate_eye_in_hand([T_bf[i] for i in keep], [T_ct[i] for i in keep])
    assert pose_error(X, T_FLANGE_CAMERA)[0] < 1e-9
    # Two stations each 179 deg from the first: only one pair is left -> refuse.
    flip = Pose(rotvec_to_matrix(np.radians(179.0) * np.array([0, 0.6, 0.8])), [0.4, 0.1, 0.3], "base", "flange")
    flip2 = Pose(rotvec_to_matrix(np.radians(179.0) * np.array([0.8, 0, 0.6])), [0.4, 0.1, 0.3], "base", "flange")
    cam = SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, 0.0, 0.0)
    T3 = [T_bf[0], flip, flip2]
    T3_ct = [cam.true_T_camera_target(T) for T in T3]
    with pytest.raises(DegenerateCalibrationError, match="station pairs"):
        calibrate_eye_in_hand(T3, T3_ct)


def test_small_rotations_warn():
    with pytest.warns(UserWarning, match="poorly determined"):
        calibrate_eye_in_hand(*collect(n=6, spread=np.radians(3)))


def test_holdout_check_is_not_biased_low():
    T_bf, T_ct = collect(n=20, spread=np.radians(45), sigma_t=0.5e-3, sigma_r=np.radians(0.1), seed=4)
    h = holdout_check(T_bf, T_ct, n_holdout=5)
    assert (h["T_flange_camera"].parent, h["T_flange_camera"].child) == ("flange", "camera")
    # Held-out stations see the full camera noise (~0.87 mm 3D rms) plus the X error.
    assert 0.5e-3 < h["holdout_trans_rms"] < 3e-3
    with pytest.raises(ValueError, match="fit stations"):
        holdout_check(T_bf[:4], T_ct[:4], n_holdout=2)


def test_planning_with_perturbed_nominal_X_still_calibrates():
    """Plan with a CAD mount 2 cm and 5 deg off; observe with the TRUE mount."""
    X_cad = Pose(rotvec_to_matrix([0.0, np.radians(5), 0.0]) @ T_FLANGE_CAMERA.R,
                 T_FLANGE_CAMERA.t + [0.02, 0.0, 0.0], "flange", "camera")
    rng = np.random.default_rng(9)
    Q = plan_calibration_joints(T_BASE_TARGET, X_cad, 20, np.radians(45), rng, Q_HOME)
    cam = SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, 0.5e-3, np.radians(0.1), rng)
    T_bf = robot_poses(Q)
    dt, dr = pose_error(calibrate_eye_in_hand(T_bf, [cam.observe(T) for T in T_bf]), T_FLANGE_CAMERA)
    assert dt < 1.5e-3 and dr < np.radians(0.15)


def test_planner_avoids_near_180_pairs():
    from calib.hand_eye import MAX_PAIR_ANGLE
    from core.transforms import rotation_angle
    Q = plan_calibration_joints(T_BASE_TARGET, T_FLANGE_CAMERA, 20, np.radians(90),
                                np.random.default_rng(2), Q_HOME)
    R = [T.R for T in robot_poses(Q)]
    assert max(rotation_angle(a, b) for i, a in enumerate(R) for b in R[i + 1:]) <= MAX_PAIR_ANGLE
