"""Tests for sim/camera.py: simulated eye-in-hand camera."""

import numpy as np
import pytest

from core.transforms import Pose, matrix_to_rotvec, pose_error, rotvec_to_matrix
from sim.camera import SimCamera

T_FLANGE_CAMERA = Pose(rotvec_to_matrix([0.05, -0.1, 1.5]), [0.03, -0.07, 0.05], "flange", "camera")
T_BASE_TARGET = Pose(np.eye(3), [0.5, -0.1, 0.0], "base", "target")
# Flange 0.45 m above the target, flange z pointing down: camera looks at the target.
T_BASE_FLANGE = Pose(rotvec_to_matrix([np.pi, 0.0, 0.0]), [0.5, -0.1, 0.45], "base", "flange")


def make(**kw):
    return SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, **kw)


def test_zero_noise_is_exact_chain():
    cam = make(sigma_trans=0.0, sigma_rot=0.0)
    T = cam.observe(T_BASE_FLANGE)
    assert (T.parent, T.child) == ("camera", "target")
    # Closing the loop: base -> flange -> camera -> target must equal base -> target.
    T_loop = T_BASE_FLANGE @ T_FLANGE_CAMERA @ T
    dt, dr = pose_error(T_loop, T_BASE_TARGET)
    assert dt < 1e-12 and dr < 1e-12


def test_noise_statistics_match_sigmas():
    s_t, s_r = 0.5e-3, np.radians(0.1)
    cam = make(sigma_trans=s_t, sigma_rot=s_r, rng=np.random.default_rng(1))
    T0 = cam.true_T_camera_target(T_BASE_FLANGE)
    dts, drs = [], []
    for _ in range(4000):
        T = cam.observe(T_BASE_FLANGE)
        dts.append(T.t - T0.t)
        drs.append(matrix_to_rotvec(T.R @ T0.R.T))  # left perturbation, camera frame
    dts, drs = np.array(dts), np.array(drs)
    np.testing.assert_allclose(dts.std(axis=0), s_t, rtol=0.06)
    np.testing.assert_allclose(drs.std(axis=0), s_r, rtol=0.06)
    assert np.all(np.abs(dts.mean(axis=0)) < 4 * s_t / np.sqrt(4000))


def test_seeded_rng_is_reproducible():
    a = make(rng=np.random.default_rng(7)).observe(T_BASE_FLANGE)
    b = make(rng=np.random.default_rng(7)).observe(T_BASE_FLANGE)
    assert np.array_equal(a.R, b.R) and np.array_equal(a.t, b.t)


def test_target_behind_camera_raises():
    T_up = Pose(np.eye(3), [0.5, -0.1, 0.45], "base", "flange")  # flange z up: looks away
    with pytest.raises(ValueError, match="behind"):
        make().observe(T_up)


def test_wrong_frames_or_sigma_raise():
    with pytest.raises(ValueError, match="T_flange_camera"):
        SimCamera(T_FLANGE_CAMERA.inv(), T_BASE_TARGET)
    with pytest.raises(ValueError, match="T_base_target"):
        SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET.inv())
    with pytest.raises(ValueError, match="sigma"):
        make(sigma_trans=-1.0)


def test_camera_can_measure_a_part_frame():
    T_base_part = Pose(np.eye(3), [0.5, -0.1, 0.0], "base", "part")
    cam = SimCamera(T_FLANGE_CAMERA, T_base_part, sigma_trans=0.0, sigma_rot=0.0, target_frame="part")
    T = cam.observe(T_BASE_FLANGE)
    assert (T.parent, T.child) == ("camera", "part")
    with pytest.raises(ValueError, match="T_base_part"):
        SimCamera(T_FLANGE_CAMERA, T_BASE_TARGET, target_frame="part")
