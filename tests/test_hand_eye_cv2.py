"""Cross-check our Park-Martin solver against OpenCV's calibrateHandEye.

Optional: cv2 is not a project dependency (skipped if not installed).
OpenCV names: gripper2base = T_base_flange, target2cam = T_camera_target,
output cam2gripper = T_flange_camera. OpenCV's Park also uses all pairs (i < j):
with noise its ROTATION equals ours to ~1e-13 rad (same algorithm); the
translation step differs in detail and agrees to a fraction of a mm.
"""

import numpy as np
import pytest

from calib.hand_eye import calibrate_eye_in_hand
from core.transforms import Pose, pose_error
from tests.test_hand_eye import T_FLANGE_CAMERA, collect

cv2 = pytest.importorskip("cv2")
METHODS = {"PARK": cv2.CALIB_HAND_EYE_PARK, "TSAI": cv2.CALIB_HAND_EYE_TSAI}


def cv2_hand_eye(T_bf, T_ct, method) -> Pose:
    R, t = cv2.calibrateHandEye([T.R for T in T_bf], [T.t for T in T_bf],
                                [T.R for T in T_ct], [T.t for T in T_ct], method=method)
    return Pose(R, t.ravel(), "flange", "camera")


@pytest.mark.parametrize("method", METHODS)
def test_cv2_agrees_without_noise(method):
    T_bf, T_ct = collect(n=8, seed=4)
    X_cv = cv2_hand_eye(T_bf, T_ct, METHODS[method])
    assert pose_error(X_cv, T_FLANGE_CAMERA)[0] < 1e-6
    dt, dr = pose_error(calibrate_eye_in_hand(T_bf, T_ct), X_cv)
    assert dt < 1e-6 and dr < 1e-6


def test_rotation_identical_to_cv2_park_with_noise():
    for seed in range(5):
        T_bf, T_ct = collect(n=12, spread=np.radians(45), sigma_t=0.5e-3,
                             sigma_r=np.radians(0.1), seed=seed)
        dt, dr = pose_error(calibrate_eye_in_hand(T_bf, T_ct),
                            cv2_hand_eye(T_bf, T_ct, cv2.CALIB_HAND_EYE_PARK))
        assert dr < 1e-9 and dt < 0.5e-3


@pytest.mark.parametrize("method", METHODS)
def test_cv2_similar_accuracy_with_noise(method):
    ours, theirs = [], []
    for seed in range(20):
        T_bf, T_ct = collect(n=15, spread=np.radians(45), sigma_t=0.5e-3,
                             sigma_r=np.radians(0.1), seed=seed)
        ours.append(pose_error(calibrate_eye_in_hand(T_bf, T_ct), T_FLANGE_CAMERA))
        theirs.append(pose_error(cv2_hand_eye(T_bf, T_ct, METHODS[method]), T_FLANGE_CAMERA))
    ours, theirs = np.median(ours, axis=0), np.median(theirs, axis=0)
    # Same order of accuracy (within 2x), both sub-mm / sub-0.1 deg.
    assert ours[0] < 2 * theirs[0] and ours[1] < 2 * theirs[1]
    assert ours[0] < 1e-3 and ours[1] < np.radians(0.1)
