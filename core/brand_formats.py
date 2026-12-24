"""Robot brand pose formats <-> internal Pose (SI, named frames).

Every brand writes the same TCP pose differently. This module is the ONLY
place where mm and degrees exist; everything inside the system is m and rad.

| Brand | Position | Orientation                                  | Values           |
|-------|----------|----------------------------------------------|------------------|
| ABB   | mm       | quaternion q1..q4 = (w, x, y, z)             | x y z q1 q2 q3 q4|
| KUKA  | mm       | A, B, C deg:  R = Rz(A) @ Ry(B) @ Rx(C)      | X Y Z A B C      |
| FANUC | mm       | W, P, R deg:  R = Rz(R) @ Ry(P) @ Rx(W)      | X Y Z W P R      |
| UR    | m        | rotation vector rx ry rz (rad)               | x y z rx ry rz   |
| YASKAWA | mm     | Rx, Ry, Rz deg: R = Rz(Rz) @ Ry(Ry) @ Rx(Rx) | X Y Z Rx Ry Rz   |
| COMAU [A] | mm   | e1, e2, e3 deg: R = Rz(e1) @ Ry(e2) @ Rz(e3) | X Y Z e1 e2 e3   |

KUKA ABC and FANUC WPR are the SAME rotation convention (Z-Y-X, i.e. yaw,
pitch, roll), only the letters are listed in a different order: KUKA lists the
Z angle first (A), FANUC lists the X angle first (W). Swapping them is the
classic cross-brand bug. Yaskawa Rx Ry Rz (default setting) is the same
convention as FANUC WPR, listed in the same order (x angle first).

COMAU IS AN ASSUMPTION [A]: the fact sheet (public sources, step 9)
has "mm and deg [A], Euler order unknown". A quick search for a public COMAU
document (2026-12-07) did not confirm the order, see from_comau.
"""

import numpy as np

from core.transforms import (
    Pose,
    matrix_to_quat,
    matrix_to_rotvec,
    quat_canonical,
    quat_to_matrix,
    rotvec_to_matrix,
    validate_rotation,
)

MM_TO_M = 1e-3
M_TO_MM = 1e3

# Below this |cos(pitch)| we are AT gimbal lock (pitch = ±90°): yaw and roll
# turn about the same axis, only their sum/difference is defined, and roll read
# from R21/R22 (both ~0) would be pure rounding noise. There we fix roll = 0.
# Yaw is always computed CONSISTENTLY with the chosen roll (see below), so the
# reconstructed matrix is exact on both sides of the threshold. Forcing roll = 0
# drops at most ~cos(pitch) from the matrix, so the threshold is tiny: 1e-14 is
# ~100x the rounding noise of an exact lock (cos(π/2) = 6e-17 in float64), and
# bounds the round-trip matrix error at ~2e-14 (measured, see tests).
_GIMBAL_EPS = 1e-14

# Honest ABB data (6 decimals) is within ~1e-6 of unit norm.
_ABB_QUAT_NORM_TOL = 1e-3


def _values(v, n: int, brand: str) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.shape != (n,):
        raise ValueError(f"{brand} pose must have {n} values, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{brand} pose contains NaN or inf: {v}")
    return v


# =============================================================================
# Z-Y-X Euler angles (shared by KUKA and FANUC), radians
# =============================================================================

def euler_zyx_to_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in rad.

    Read right to left in a FIXED frame: roll about x, then pitch about y,
    then yaw about z. (Equivalently: yaw, pitch, roll about the moving axes.)
    """
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def matrix_to_euler_zyx(R) -> tuple[float, float, float]:
    """Rotation matrix -> (yaw, pitch, roll) in rad with R = Rz(yaw) Ry(pitch) Rx(roll).

    Ranges: yaw, roll in [-π, π], pitch in [-π/2, π/2].
    Gimbal lock (pitch = ±90°): only yaw ∓ roll is defined; we return roll = 0
    and put the whole turn into yaw. The matrix is still reproduced exactly.
    """
    R = validate_rotation(R)
    # R[2,0] = -sin(pitch); hypot(R00, R10) = |cos(pitch)| >= 0. atan2 instead
    # of asin(-R20): asin is flat near ±90° and returns NaN if rounding gives
    # |R20| slightly above 1.
    cos_p = np.hypot(R[0, 0], R[1, 0])
    pitch = np.arctan2(-R[2, 0], cos_p)
    # R21 = cos p · sin r, R22 = cos p · cos r.
    roll = np.arctan2(R[2, 1], R[2, 2]) if cos_p > _GIMBAL_EPS else 0.0
    # Consistent yaw: R @ Rx(roll).T = Rz(yaw) @ Ry(pitch), whose column 1 is
    # (-sin yaw, cos yaw, 0). Reading yaw from it (instead of from R00/R10, which
    # are scaled by cos p) means any rounding error in roll is absorbed by yaw,
    # not added to it. Near ±90° the separate formulas lose up to ~5e-7 in the
    # matrix; this one stays at rounding level for every pitch. At the lock
    # (roll = 0) it reduces to yaw = atan2(-R01, R11).
    sr, cr = np.sin(roll), np.cos(roll)
    yaw = np.arctan2(sr * R[0, 2] - cr * R[0, 1], cr * R[1, 1] - sr * R[1, 2])
    return float(yaw), float(pitch), float(roll)


# =============================================================================
# Brand adapters. from_*: brand values -> Pose (SI). to_*: Pose -> brand values.
# Frame names are required: the robot does not tell you which base/tool/user
# frame the numbers are in, the integrator must.
# =============================================================================

def from_abb(v, parent: str, child: str) -> Pose:
    """ABB robtarget [x, y, z (mm), q1, q2, q3, q4] with q1 = w (scalar first)."""
    v = _values(v, 7, "ABB")
    # ABB shows quaternions rounded to ~6 decimals (norm off by ~1e-6): accept and
    # renormalize. A norm far from 1 means a typo or a wrong field: reject it.
    norm = np.linalg.norm(v[3:])
    if abs(norm - 1.0) > _ABB_QUAT_NORM_TOL:
        raise ValueError(f"ABB quaternion norm is {norm:.6f}, expected 1 (+-{_ABB_QUAT_NORM_TOL})")
    return Pose(quat_to_matrix(v[3:]), v[:3] * MM_TO_M, parent, child)


def to_abb(T: Pose) -> np.ndarray:
    """Pose -> [x, y, z (mm), q1..q4], q1 >= 0 (canonical sign)."""
    return np.concatenate((T.t * M_TO_MM, quat_canonical(matrix_to_quat(T.R))))


def from_kuka(v, parent: str, child: str) -> Pose:
    """KUKA [X, Y, Z (mm), A, B, C (deg)], R = Rz(A) Ry(B) Rx(C)."""
    v = _values(v, 6, "KUKA")
    a, b, c = np.deg2rad(v[3:])
    return Pose(euler_zyx_to_matrix(a, b, c), v[:3] * MM_TO_M, parent, child)


def to_kuka(T: Pose) -> np.ndarray:
    yaw, pitch, roll = matrix_to_euler_zyx(T.R)
    return np.concatenate((T.t * M_TO_MM, np.rad2deg([yaw, pitch, roll])))


def from_fanuc(v, parent: str, child: str) -> Pose:
    """FANUC [X, Y, Z (mm), W, P, R (deg)], R = Rz(R) Ry(P) Rx(W). Note W comes first."""
    v = _values(v, 6, "FANUC")
    w, p, r = np.deg2rad(v[3:])
    return Pose(euler_zyx_to_matrix(r, p, w), v[:3] * MM_TO_M, parent, child)


def to_fanuc(T: Pose) -> np.ndarray:
    yaw, pitch, roll = matrix_to_euler_zyx(T.R)
    return np.concatenate((T.t * M_TO_MM, np.rad2deg([roll, pitch, yaw])))


def from_ur(v, parent: str, child: str) -> Pose:
    """UR [x, y, z (m), rx, ry, rz (rad, rotation vector)]. Already SI."""
    v = _values(v, 6, "UR")
    return Pose(rotvec_to_matrix(v[3:]), v[:3], parent, child)


def to_ur(T: Pose) -> np.ndarray:
    """Pose -> [x, y, z (m), rx, ry, rz], rotation angle in [0, π] (shortest)."""
    return np.concatenate((T.t, matrix_to_rotvec(T.R)))


def from_yaskawa(v, parent: str, child: str) -> Pose:
    """Yaskawa [X, Y, Z (mm), Rx, Ry, Rz (deg)], R = Rz(Rz) Ry(Ry) Rx(Rx) (S-3p, Basler).

    Same convention and order as FANUC WPR; kept as its own name so a call site
    says which brand it speaks.
    """
    v = _values(v, 6, "Yaskawa")
    rx, ry, rz = np.deg2rad(v[3:])
    return Pose(euler_zyx_to_matrix(rz, ry, rx), v[:3] * MM_TO_M, parent, child)


def to_yaskawa(T: Pose) -> np.ndarray:
    yaw, pitch, roll = matrix_to_euler_zyx(T.R)
    return np.concatenate((T.t * M_TO_MM, np.rad2deg([roll, pitch, yaw])))


# =============================================================================
# Z-Y-Z Euler angles (COMAU, ASSUMED), radians
# =============================================================================

def euler_zyz_to_matrix(a: float, b: float, c: float) -> np.ndarray:
    """R = Rz(a) @ Ry(b) @ Rz(c), angles in rad (z, then the NEW y, then the new z)."""
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    Rza = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    Ryb = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    Rzc = np.array([[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]])
    return Rza @ Ryb @ Rzc


def matrix_to_euler_zyz(R) -> tuple[float, float, float]:
    """Rotation matrix -> (a, b, c) in rad with R = Rz(a) Ry(b) Rz(c), b in [0, π].

    Gimbal lock is at b = 0 AND b = π (the two z turns share an axis; only a ± c
    is defined). There we return c = 0 and put the whole turn into a. As for
    Z-Y-X, a is read consistently with c, so the matrix is reproduced exactly.
    """
    R = validate_rotation(R)
    sin_b = np.hypot(R[0, 2], R[1, 2])          # R02 = cos a sin b, R12 = sin a sin b
    b = np.arctan2(sin_b, R[2, 2])               # R22 = cos b
    c = np.arctan2(R[2, 1], -R[2, 0]) if sin_b > _GIMBAL_EPS else 0.0  # R20 = -sin b cos c, R21 = sin b sin c
    # M = R @ Rz(c).T = Rz(a) Ry(b); its column 1 is (-sin a, cos a, 0).
    sc, cc = np.sin(c), np.cos(c)
    m01 = R[0, 0] * sc + R[0, 1] * cc
    m11 = R[1, 0] * sc + R[1, 1] * cc
    a = np.arctan2(-m01, m11)
    return float(a), float(b), float(c)


def from_comau(v, parent: str, child: str) -> Pose:
    """COMAU POS [X, Y, Z (mm), e1, e2, e3 (deg)], ASSUMED R = Rz(e1) Ry(e2) Rz(e3).

    !!! ASSUMPTION [A], NOT VERIFIED !!!
    Z-Y-Z Euler angles are common on industrial controllers, and are what we
    believe COMAU PDL2 POSITION uses, but no public COMAU document confirming the
    order was found on 2026-12-07 (tried: web search for the PDL2 POSITION
    definition; robodk.com/blog/robot-euler-angles lists no COMAU entry; the COMAU
    MyCo software manual PDF on Comau's storage could not be text-searched here).
    Verify on a real controller with one known pose before trusting it:
    tests/test_brand_formats.py::test_comau_zyz_assumption_is_pinned pins it.
    """
    v = _values(v, 6, "COMAU")
    a, b, c = np.deg2rad(v[3:])
    return Pose(euler_zyz_to_matrix(a, b, c), v[:3] * MM_TO_M, parent, child)


def to_comau(T: Pose) -> np.ndarray:
    """Pose -> [X Y Z mm, e1 e2 e3 deg], e2 in [0, 180]. ASSUMED Z-Y-Z, see from_comau."""
    return np.concatenate((T.t * M_TO_MM, np.rad2deg(matrix_to_euler_zyz(T.R))))


# =============================================================================
# KUKA RSI-style correction (step 9). NOT a pose: a SPLIT correction relative to
# a nominal pose N, both parts expressed in the base frame:
#     t = t_N + dt          (translation ADDED)
#     R = dR @ R_N          (rotation pre-multiplied, about the TCP, not about base origin)
# Composing it as a T_base_base (D @ T_N) would also rotate t_N about the base
# origin: a different, wrong pose. Hence plain arrays, never a Pose.
# =============================================================================

def to_kuka_correction(dt_m, dR) -> np.ndarray:
    """(dt [m], dR) -> RSI RKorr [dX dY dZ (mm), A B C (deg)], dR = Rz(A) Ry(B) Rx(C)."""
    dt_m = np.asarray(dt_m, dtype=float)
    if dt_m.shape != (3,) or not np.all(np.isfinite(dt_m)):
        raise ValueError(f"correction translation must be 3 finite values, got {dt_m}")
    return np.concatenate((dt_m * M_TO_MM, np.rad2deg(matrix_to_euler_zyx(dR))))


def from_kuka_correction(v) -> tuple[np.ndarray, np.ndarray]:
    """RSI RKorr [dX dY dZ (mm), A B C (deg)] -> (dt [m], dR)."""
    v = _values(v, 6, "KUKA correction")
    a, b, c = np.deg2rad(v[3:])
    return v[:3] * MM_TO_M, euler_zyx_to_matrix(a, b, c)


# =============================================================================
# Yaskawa-like INCREMENT (step 9b). The API production systems use on Yaskawa is not public
# [A]; an IncrementMove-like mode adds, each 4 ms cycle, a small increment to the
# robot's CURRENT command pose. Same split as the KUKA correction (translation
# added, rotation pre-multiplied, both in base), but relative to the current
# command, not to a pose fixed at stream start. Plain arrays, never a Pose.
# =============================================================================

def to_yaskawa_increment(dt_m, dR) -> np.ndarray:
    """(dt [m], dR) -> [dX dY dZ (mm), dRx dRy dRz (deg)], dR = Rz(dRz) Ry(dRy) Rx(dRx)."""
    dt_m = np.asarray(dt_m, dtype=float)
    if dt_m.shape != (3,) or not np.all(np.isfinite(dt_m)):
        raise ValueError(f"increment translation must be 3 finite values, got {dt_m}")
    yaw, pitch, roll = matrix_to_euler_zyx(dR)
    return np.concatenate((dt_m * M_TO_MM, np.rad2deg([roll, pitch, yaw])))


def from_yaskawa_increment(v) -> tuple[np.ndarray, np.ndarray]:
    """[dX dY dZ (mm), dRx dRy dRz (deg)] -> (dt [m], dR)."""
    v = _values(v, 6, "Yaskawa increment")
    rx, ry, rz = np.deg2rad(v[3:])
    return v[:3] * MM_TO_M, euler_zyx_to_matrix(rz, ry, rx)
