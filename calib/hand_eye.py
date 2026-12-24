"""Eye-in-hand calibration: find X = T_flange_camera from AX = XB.

Data: N robot poses T_base_flange_i (from the controller / FK) and, at each,
the camera's measurement of a fixed target T_camera_target_i.

Relative motions, for a pair of stations (i, j):
    A_ij = T_base_flange_i^-1 @ T_base_flange_j     = T_flange_i_flange_j  (robot)
    B_ij = T_camera_target_i  @ T_camera_target_j^-1 = T_camera_i_camera_j  (camera)
Both describe the same physical motion of the rigid flange+camera body, seen
from the flange and from the camera, so  A X = X B.
(Proof: T_base_target is fixed, T_base_flange_i X T_camera_target_i = T_base_target
for every i; equate i and j and rearrange.)

Solver: Park & Martin (1994), closed form.
- Rotation: R_A R_X = R_X R_B  =>  alpha = R_X beta  with alpha = log(R_A),
  beta = log(R_B) (rotation vectors). Best R_X over all pairs is an orthogonal
  Procrustes problem: R_X = argmin sum |alpha_k - R beta_k|^2, solved by SVD of
  M = sum alpha_k beta_k^T. (Park-Martin write it (M'^T M')^-1/2 M'^T with
  M' = M^T: the same polar factor; the SVD form also guarantees det = +1.)
- Translation: (R_A - I) t_X = R_X t_B - t_A, stacked, linear least squares.

Observability: a rotation about one axis leaves X unknown along that axis
(rotate about it and nothing changes). We need at least two motions with
NON-PARALLEL rotation axes, so at least 3 stations; checked explicitly.

Near-180 deg pairs are DROPPED: log(R) at theta ~ pi has an ambiguous axis
sign. alpha (exact robot data) and beta (noisy camera) can then land on
opposite signs, alpha ~ -R_X beta, and that pair has the LARGEST weight in M:
X can come out hundreds of mm off with no error raised.
"""

import warnings
from itertools import combinations

import numpy as np

from core.transforms import Pose, matrix_to_rotvec, mean_pose, pose_error, rotation_angle
from core.ur5e import DH, UR5E_DH, UnreachableError, fk, ik_closest, near_singularities

MIN_POSES = 3
# Heuristic: smallest/largest singular value of the stacked rotation vectors.
# Below this the axes are (nearly) parallel, the X component along them is
# unobservable and least squares would return noise. For two equal rotations
# whose axes are theta apart, s2/s1 = tan(theta/2): 0.05 ~ 5.7 deg (the ratio
# also depends on the rotation sizes and the number of pairs).
MIN_AXIS_SPREAD = 0.05
# Below this total rotation (rad) there is no rotation information at all.
MIN_ROTATION = 1e-6
# Pairs rotated more than this are dropped (axis sign of log(R) ambiguous at pi).
MAX_PAIR_ANGLE = np.radians(170.0)
# Largest pair rotation below this: still solvable, but the error explodes as
# noise / angle (10 poses at a 5 deg spread give ~8 mm). Warn.
MIN_USEFUL_ANGLE = np.radians(10.0)


class DegenerateCalibrationError(ValueError):
    """The poses do not determine X (too few, or rotations about parallel axes)."""


# Fixed frame names (the step-10 demo uses the same ones). Being strict is the
# point: an inverted input list (T_flange_base, T_target_camera) still gives
# relative motions that map a frame to itself, so only the NAMES catch it.
ROBOT_FRAMES = ("base", "flange")
CAMERA_FRAMES = ("camera", "target")


def _check_frames(poses, expected: tuple[str, str], what: str) -> None:
    bad = sorted({(T.parent, T.child) for T in poses} - {expected})
    if bad:
        raise ValueError(f"{what} must all be T_{expected[0]}_{expected[1]}, got {bad}")


def relative_motions(T_base_flange_list, T_camera_target_list):
    """All pairs (i < j): A = T_flange_i_flange_j, B = T_camera_i_camera_j.

    Returns (A_list, B_list) of Poses with frames (flange, flange) and
    (camera, camera). The frame names are the guard against the classic order
    bug: T_base_flange_i @ T_base_flange_j^-1 would come out as (base, base),
    T_camera_target_i^-1 @ T_camera_target_j as (target, target), and both
    are rejected below.
    """
    if len(T_base_flange_list) != len(T_camera_target_list):
        raise ValueError(f"{len(T_base_flange_list)} robot poses but {len(T_camera_target_list)} camera poses")
    _check_frames(T_base_flange_list, ROBOT_FRAMES, "robot poses")
    _check_frames(T_camera_target_list, CAMERA_FRAMES, "camera poses")
    A_list, B_list = [], []
    for i, j in combinations(range(len(T_base_flange_list)), 2):
        A = T_base_flange_list[i].inv() @ T_base_flange_list[j]
        B = T_camera_target_list[i] @ T_camera_target_list[j].inv()
        if (A.parent, A.child) != ("flange", "flange") or (B.parent, B.child) != ("camera", "camera"):
            raise ValueError(f"relative motions must be T_flange_flange and T_camera_camera, got "
                             f"A = T_{A.parent}_{A.child}, B = T_{B.parent}_{B.child}")
        A_list.append(A)
        B_list.append(B)
    return A_list, B_list


def solve_ax_xb(A_list, B_list) -> tuple[np.ndarray, np.ndarray]:
    """Park-Martin closed form. Returns (R_X, t_X) as arrays (frames: A's, B's).

    Pairs whose ROBOT rotation exceeds MAX_PAIR_ANGLE are dropped first (the
    robot data is exact, so this choice does not depend on camera noise).
    """
    alphas = np.array([matrix_to_rotvec(A.R) for A in A_list]).reshape(-1, 3)  # (K, 3)
    keep = np.linalg.norm(alphas, axis=1) <= MAX_PAIR_ANGLE
    if np.count_nonzero(keep) < 2:
        raise DegenerateCalibrationError(
            f"only {np.count_nonzero(keep)} station pairs rotate less than "
            f"{np.degrees(MAX_PAIR_ANGLE):.0f} deg; need >= 2 (near-180 deg pairs are ambiguous)")
    A_list = [A for A, k in zip(A_list, keep) if k]
    B_list = [B for B, k in zip(B_list, keep) if k]
    alphas = alphas[keep]
    betas = np.array([matrix_to_rotvec(B.R) for B in B_list])

    # Degeneracy check on the robot motions (exact data, not camera noise).
    s = np.linalg.svd(alphas, compute_uv=False) if len(alphas) else np.zeros(1)
    if s[0] < MIN_ROTATION:
        raise DegenerateCalibrationError("no rotation between poses: X is unobservable")
    if len(s) < 2 or s[1] / s[0] < MIN_AXIS_SPREAD:
        raise DegenerateCalibrationError(
            f"all rotations are about (nearly) parallel axes (spread {s[1] / s[0] if len(s) > 1 else 0:.3f} "
            f"< {MIN_AXIS_SPREAD}): X is unobservable along that axis; tilt the flange about another axis")
    if np.linalg.norm(alphas, axis=1).max() < MIN_USEFUL_ANGLE:
        warnings.warn(f"largest rotation between stations is {np.degrees(np.linalg.norm(alphas, axis=1).max()):.1f} deg "
                      f"(< {np.degrees(MIN_USEFUL_ANGLE):.0f}): X will be poorly determined; spread the views more",
                      stacklevel=3)

    # Rotation: orthogonal Procrustes, alpha_k ~ R_X beta_k.
    M = alphas.T @ betas  # sum alpha beta^T
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])  # force det = +1 (no mirror)
    R_X = U @ D @ Vt

    # Translation: (R_A - I) t_X = R_X t_B - t_A, all pairs stacked.
    C = np.vstack([A.R - np.eye(3) for A in A_list])
    d = np.concatenate([R_X @ B.t - A.t for A, B in zip(A_list, B_list)])
    t_X, *_ = np.linalg.lstsq(C, d, rcond=None)
    return R_X, t_X


def calibrate_eye_in_hand(T_base_flange_list, T_camera_target_list) -> Pose:
    """One-call API (step 10): robot poses + target observations -> T_flange_camera.

    T_base_flange_list: N poses T_base_flange (controller / FK).
    T_camera_target_list: N poses T_camera_target, measured at those robot poses.
    Raises DegenerateCalibrationError if N < 3 or the rotations cannot fix X.
    """
    if len(T_base_flange_list) < MIN_POSES:
        raise DegenerateCalibrationError(f"need at least {MIN_POSES} poses, got {len(T_base_flange_list)}")
    A_list, B_list = relative_motions(T_base_flange_list, T_camera_target_list)
    R_X, t_X = solve_ax_xb(A_list, B_list)
    return Pose(R_X, t_X, "flange", "camera")


def hand_eye_residuals(T_base_flange_list, T_camera_target_list, T_flange_camera: Pose) -> dict:
    """What you can check on a real line, where the true X is unknown.

    The target is fixed, so T_base_target_i = T_base_flange_i @ X @ T_camera_target_i
    should be the same for every station. Its scatter (m, rad) around the mean is
    the practical calibration residual: camera noise + robot error + error in X.
    Also returns the mean AX vs XB mismatch over all pairs.
    Returns dict with keys: target_trans_rms, target_rot_rms, axxb_trans_rms,
    axxb_rot_rms (SI), and T_base_target (mean estimate).
    """
    T_bt = [Tbf @ T_flange_camera @ Tct for Tbf, Tct in zip(T_base_flange_list, T_camera_target_list)]
    # Rotation mean: matrix mean projected onto SO(3) (fine for a calibration's small scatter).
    T_mean = mean_pose(T_bt)
    t_mean, R_mean = T_mean.t, T_mean.R
    tr = [np.linalg.norm(T.t - t_mean) for T in T_bt]
    rr = [np.linalg.norm(matrix_to_rotvec(R_mean.T @ T.R)) for T in T_bt]

    A_list, B_list = relative_motions(T_base_flange_list, T_camera_target_list)
    X = T_flange_camera
    et, er = [], []
    for A, B in zip(A_list, B_list):
        AX = A.as_matrix() @ X.as_matrix()
        XB = X.as_matrix() @ B.as_matrix()
        et.append(np.linalg.norm(AX[:3, 3] - XB[:3, 3]))
        er.append(np.linalg.norm(matrix_to_rotvec(AX[:3, :3].T @ XB[:3, :3])))
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    return {"target_trans_rms": rms(tr), "target_rot_rms": rms(rr),
            "axxb_trans_rms": rms(et), "axxb_rot_rms": rms(er), "T_base_target": T_mean}


def holdout_check(T_base_flange_list, T_camera_target_list, n_holdout: int) -> dict:
    """Out-of-sample site check: fit X on all but the LAST n_holdout stations,
    estimate T_base_target from the fit stations, then predict the target from
    each held-out station and report the rms error (m, rad).

    The in-sample scatter of hand_eye_residuals reads low (X was fitted to
    those very stations); this one is what a pass/fail threshold should use.
    """
    n_fit = len(T_base_flange_list) - n_holdout
    if n_holdout < 1 or n_fit < MIN_POSES:
        raise ValueError(f"need n_holdout >= 1 and >= {MIN_POSES} fit stations, got {n_holdout} of {len(T_base_flange_list)}")
    fit_bf, fit_ct = T_base_flange_list[:n_fit], T_camera_target_list[:n_fit]
    X = calibrate_eye_in_hand(fit_bf, fit_ct)
    T_bt = hand_eye_residuals(fit_bf, fit_ct, X)["T_base_target"]
    errs = [pose_error(Tbf @ X @ Tct, T_bt) for Tbf, Tct in
            zip(T_base_flange_list[n_fit:], T_camera_target_list[n_fit:])]
    et, er = np.array(errs).T
    return {"T_flange_camera": X, "holdout_trans_rms": float(np.sqrt(np.mean(et ** 2))),
            "holdout_rot_rms": float(np.sqrt(np.mean(er ** 2)))}


# =============================================================================
# Calibration pose planning: where to put the robot
# =============================================================================

def _look_at(p_camera, p_target, roll: float) -> np.ndarray:
    """R_base_camera with z from the camera toward the target, then rolled about z."""
    z = p_target - p_camera
    z /= np.linalg.norm(z)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - z * (ref @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    return np.column_stack([x, y, z])


def plan_calibration_joints(T_base_target: Pose, T_flange_camera_nominal: Pose, n: int,
                            spread: float, rng: np.random.Generator, q_seed,
                            distance: float = 0.4, dh: DH = UR5E_DH, max_tries: int = 50):
    """n joint configs that each show the target, with views spread by `spread` (rad).

    Each view: camera at `distance` from the target, its optical axis tilted from
    the target's +z by up to `spread` (uniform over the cone) and rolled about
    the optical axis by up to +-spread. Assumptions: the camera mount is only
    known NOMINALLY (CAD; X is what we calibrate), and T_base_target is known
    roughly (on site: taught by jogging the camera over it). Both only need to
    be good enough to keep the target in view. Views that are unreachable,
    near a singularity, or rotated > MAX_PAIR_ANGLE from an earlier view (the
    solver would drop that pair) are re-drawn. Returns an (n, 6) array.
    """
    if spread <= 0.0:
        raise ValueError("spread must be > 0: identical views give no rotation")
    X_inv = T_flange_camera_nominal.inv()
    Q, R_flanges = [], []
    for _ in range(n * max_tries):
        if len(Q) == n:
            break
        tilt = spread * np.sqrt(rng.uniform())  # uniform over the cone's area
        az = rng.uniform(0.0, 2 * np.pi)
        d_target = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
        p_cam = T_base_target.apply(distance * d_target)
        R = _look_at(p_cam, T_base_target.t, rng.uniform(-spread, spread))
        T_base_flange = Pose(R, p_cam, "base", "camera") @ X_inv
        try:
            q = ik_closest(T_base_flange, q_seed, dh)
        except UnreachableError:
            continue
        if near_singularities(q, dh):
            continue
        R_new = fk(q, dh).R
        if any(rotation_angle(R, R_new) > MAX_PAIR_ANGLE for R in R_flanges):
            continue
        Q.append(q)
        R_flanges.append(R_new)
    if len(Q) < n:
        raise UnreachableError(f"only {len(Q)} of {n} calibration views reachable")
    return np.array(Q)


def robot_poses(Q, dh: DH = UR5E_DH) -> list[Pose]:
    """T_base_flange for each joint config: what the controller reports."""
    return [fk(q, dh) for q in Q]
