"""Rigid-body transforms for robot guidance.

Conventions (apply to everything in this module):
- Units: SI only (m, rad). mm/deg are converted at brand boundaries, never here.
- Quaternions: shape (4,), order (w, x, y, z), Hamilton convention (i*j = k).
  SciPy uses (x, y, z, w); the reordering lives in ONE tested function (sub-step 1a, part 2).
- A unit quaternion q = (cos(θ/2), sin(θ/2)·u) rotates by angle θ about unit axis u.
  q and -q are the same rotation ("double cover").

Sub-step 1a, part 1: quaternion basics (normalize, conjugate, multiply).
"""

import numpy as np

# Below this norm a quaternion carries no usable direction: dividing by it would
# amplify noise into an arbitrary rotation. We raise instead of guessing.
_MIN_QUAT_NORM = 1e-9


def _as_quat(q) -> np.ndarray:
    """Convert input to a float (4,) array and check it, so every public function
    gets the same validation (wrong shape or NaN from upstream fails loudly here)."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,) as (w, x, y, z), got {q.shape}")
    # NaN would pass a `norm < threshold` check (any comparison with NaN is False)
    # and silently poison every pose downstream, so check it explicitly.
    if not np.all(np.isfinite(q)):
        raise ValueError(f"quaternion contains NaN or inf: {q}")
    return q


def quat_normalize(q) -> np.ndarray:
    """Return q / |q|, a unit quaternion representing the same rotation.

    Raises ValueError if |q| is (almost) zero: a zero quaternion is not a rotation,
    and in a guidance system it usually means a broken upstream pose. Failing loudly
    beats sending the robot an arbitrary orientation.
    """
    q = _as_quat(q)
    norm = np.linalg.norm(q)
    if norm < _MIN_QUAT_NORM:
        raise ValueError(f"cannot normalize quaternion with norm {norm:.3e} (not a rotation)")
    # Note: we do NOT flip the sign to force w >= 0 here. q and -q are the same
    # rotation; choosing a canonical sign is a separate, explicit decision
    # (needed for comparisons and interpolation, sub-step 1d).
    return q / norm


def quat_conjugate(q) -> np.ndarray:
    """Return the conjugate (w, -x, -y, -z).

    For a UNIT quaternion this is the inverse rotation (q ⊗ conj(q) = identity).
    For a non-unit q the inverse is conj(q) / |q|²; we only use unit quaternions.
    """
    w, x, y, z = _as_quat(q)
    return np.array([w, -x, -y, -z])


def quat_multiply(q1, q2) -> np.ndarray:
    """Hamilton product q1 ⊗ q2.

    Writing q = (w, v) with v the vector part:
        q1 ⊗ q2 = (w1·w2 − v1·v2,  w1·v2 + w2·v1 + v1 × v2)

    Order matters (the cross product is not commutative):
        R(q1 ⊗ q2) = R(q1) @ R(q2)   ->  q2 is applied FIRST, then q1.
    This matches pose composition: T_a_c = T_a_b @ T_b_c.
    """
    q1 = _as_quat(q1)
    q2 = _as_quat(q2)
    w1, v1 = q1[0], q1[1:]
    w2, v2 = q2[0], q2[1:]

    w = w1 * w2 - np.dot(v1, v2)
    # The cross-product term is where Hamilton vs JPL differs: JPL uses
    # -(v1 × v2), giving i*j = -k. Our tests pin i*j = +k.
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)

    # No normalization here: the product of two unit quaternions is unit up to
    # rounding. Callers that chain many products (e.g. integration in a 1 kHz
    # loop) renormalize explicitly so the drift is visible and controlled.
    return np.concatenate(([w], v))


# =============================================================================
# Sub-step 1a, part 2: quaternion <-> rotation matrix, SciPy reorder
# =============================================================================

# Tolerance for "is this a rotation matrix?". Products of valid rotations drift
# by ~1e-15 per operation, so 1e-6 never rejects honest data but catches
# matrices that are scaled, sheared or built in the wrong units/convention.
_ROTATION_ATOL = 1e-6
_EYE3 = np.eye(3)


def validate_rotation(R) -> np.ndarray:
    """Return R as a float (3, 3) array, or raise ValueError if it is not a rotation.

    A rotation matrix must be orthonormal (R.T @ R = I: lengths and angles kept)
    AND have det = +1. det = -1 is a reflection (a mirror): orthonormal, but it
    turns a right-handed frame into a left-handed one. This is what you get from
    e.g. flipping one axis when converting a camera convention by hand.
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"rotation matrix must have shape (3, 3), got {R.shape}")
    if not np.all(np.isfinite(R)):
        raise ValueError("rotation matrix contains NaN or inf")
    # Same tests as np.allclose / np.isclose (atol + default rtol 1e-5 x |expected|), written out: this runs in
    # every Pose() and the generic numpy helpers were ~0.7 ms of a 2-3 ms control tick (step 10).
    if not (np.abs(R.T @ R - _EYE3) <= _ROTATION_ATOL + 1e-5 * _EYE3).all():
        raise ValueError("matrix is not orthonormal (R.T @ R != I): scaled or sheared?")
    (a, b, c), (d, e, f), (g, h, i) = R.tolist()
    if not abs(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) - 1.0) <= _ROTATION_ATOL + 1e-5:
        raise ValueError("matrix has det = -1: a reflection, not a rotation")
    return R


def quat_to_matrix(q) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix R, with p_rotated = R @ p.

    We normalize first so that a slightly off-norm input (e.g. rounded to 4
    decimals by a robot controller) still gives an orthonormal matrix.
    """
    w, x, y, z = quat_normalize(q)
    # Standard Hamilton formula. Columns of R are the rotated x, y, z axes.
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion (w, x, y, z), Shepperd's method.

    Each of 4w², 4x², 4y², 4z² can be read from the diagonal:
        4w² = 1 + R00 + R11 + R22      4x² = 1 + R00 - R11 - R22
        4y² = 1 - R00 + R11 - R22      4z² = 1 - R00 - R11 + R22
    The naive method always computes w first and divides by it. Near a 180°
    turn w ≈ 0, so that division blows up rounding errors. Shepperd computes
    the LARGEST of the four first (it is always >= 1/4 of the total, so never
    near zero) and gets the other three from off-diagonal terms divided by it.

    The returned sign is whatever the chosen branch gives: q and -q are the same
    rotation. Canonicalizing the sign is a separate decision (sub-step 1d).
    """
    R = validate_rotation(R)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    candidates = [trace, R[0, 0], R[1, 1], R[2, 2]]
    k = int(np.argmax(candidates))

    if k == 0:  # w is the largest component
        s = 2.0 * np.sqrt(1.0 + trace)  # s = 4w
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif k == 1:  # x is the largest
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])  # s = 4x
        q = [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif k == 2:  # y is the largest
        s = 2.0 * np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2])  # s = 4y
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s]
    else:  # z is the largest
        s = 2.0 * np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2])  # s = 4z
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4]

    # Normalize to remove the small rounding left by sqrt and division.
    return quat_normalize(q)


def quat_canonical(q) -> np.ndarray:
    """Unit quaternion with w >= 0: one fixed sign for the same rotation.

    q and -q are the same rotation. Use this before printing, comparing
    component-wise or sending to a controller, so equal rotations always look
    equal. (Exactly at w = 0, both signs stay valid: a 180° turn.)
    """
    q = quat_normalize(q)
    return -q if q[0] < 0.0 else q


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    """Our order (w, x, y, z) -> SciPy order (x, y, z, w).

    The ONLY place the reordering happens. Mixing the two orders silently gives
    a different, still valid-looking rotation, so it must never be done inline.
    """
    w, x, y, z = _as_quat(q)
    return np.array([x, y, z, w])


def quat_xyzw_to_wxyz(q) -> np.ndarray:
    """SciPy order (x, y, z, w) -> our order (w, x, y, z). Inverse of the above."""
    x, y, z, w = _as_quat(q)
    return np.array([w, x, y, z])


# =============================================================================
# Sub-step 1a, part 3: Pose with named frames
# =============================================================================

class Pose:
    """Rigid transform T_parent_child: the pose of frame `child` expressed in `parent`.

        p_parent = R @ p_child + t      (t in metres, in the parent frame)

    Frame names travel with the data, so composing poses in the wrong order
    raises immediately instead of producing a plausible but wrong robot target.
    Poses are immutable: R and t are read-only copies, so a pose shared between
    threads (vision -> control) can never be changed under someone's feet.
    """

    def __init__(self, R, t, parent: str, child: str):
        R = validate_rotation(R).copy()
        t = np.array(t, dtype=float)  # np.array (not asarray) always copies
        if t.shape != (3,):
            raise ValueError(f"translation must have shape (3,), got {t.shape}")
        if not np.all(np.isfinite(t)):
            raise ValueError("translation contains NaN or inf")
        for name in (parent, child):
            if not isinstance(name, str) or not name:
                raise ValueError(f"frame names must be non-empty strings, got {name!r}")
        R.flags.writeable = False
        t.flags.writeable = False
        self.R, self.t, self.parent, self.child = R, t, parent, child

    # --- constructors -------------------------------------------------------

    @classmethod
    def identity(cls, frame: str) -> "Pose":
        """T_frame_frame: no rotation, no translation."""
        return cls(np.eye(3), np.zeros(3), frame, frame)

    @classmethod
    def from_quat(cls, q, t, parent: str, child: str) -> "Pose":
        return cls(quat_to_matrix(q), t, parent, child)

    @classmethod
    def from_matrix(cls, T, parent: str, child: str) -> "Pose":
        """From a 4x4 homogeneous matrix [[R, t], [0, 0, 0, 1]]."""
        T = np.asarray(T, dtype=float)
        if T.shape != (4, 4):
            raise ValueError(f"homogeneous matrix must have shape (4, 4), got {T.shape}")
        # A wrong bottom row means it is not a rigid transform (e.g. a projection).
        if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0]):
            raise ValueError(f"bottom row must be [0, 0, 0, 1], got {T[3]}")
        return cls(T[:3, :3], T[:3, 3], parent, child)

    # --- conversions --------------------------------------------------------

    def as_matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    @property
    def quat(self) -> np.ndarray:
        """Rotation as (w, x, y, z). Sign is not canonical (see matrix_to_quat)."""
        return matrix_to_quat(self.R)

    # --- operations ---------------------------------------------------------

    def __matmul__(self, other: "Pose") -> "Pose":
        """T_a_c = T_a_b @ T_b_c. The inner frames (b) must match and cancel."""
        if not isinstance(other, Pose):
            # Points have no frame name, so `pose @ array` would skip the frame
            # check. Force the explicit, readable call instead.
            raise TypeError("Pose @ Pose only; use pose.apply(points) for points")
        if self.child != other.parent:
            raise ValueError(
                f"frame mismatch: T_{self.parent}_{self.child} @ T_{other.parent}_{other.child} "
                f"(inner frames '{self.child}' and '{other.parent}' must be equal)"
            )
        # Apply `other` first (child -> b), then `self` (b -> parent):
        #   p_a = R_ab (R_bc p_c + t_bc) + t_ab = (R_ab R_bc) p_c + (R_ab t_bc + t_ab)
        return Pose(self.R @ other.R, self.R @ other.t + self.t, self.parent, other.child)

    def inv(self) -> "Pose":
        """T_b_a from T_a_b. Uses R.T (exact for rotations, no matrix inversion)."""
        # From p_a = R p_b + t  =>  p_b = R.T (p_a - t) = R.T p_a - R.T t
        R_inv = self.R.T
        return Pose(R_inv, -R_inv @ self.t, self.child, self.parent)

    def apply(self, points) -> np.ndarray:
        """Map points from the child frame to the parent frame: p_parent = R p_child + t.

        Accepts one point (3,) or a batch (N, 3), the shape point clouds come in.
        """
        p = np.asarray(points, dtype=float)
        if p.shape == (3,):
            return self.R @ p + self.t
        if p.ndim == 2 and p.shape[1] == 3:
            # Rows are points, so (R @ p.T).T = p @ R.T; t broadcasts over rows.
            return p @ self.R.T + self.t
        raise ValueError(f"points must have shape (3,) or (N, 3), got {p.shape}")

    def __repr__(self) -> str:
        return f"Pose(T_{self.parent}_{self.child}, t={self.t.round(6).tolist()}, q={self.quat.round(6).tolist()})"


# =============================================================================
# Sub-step 1b: rotation vector (axis-angle), the exp and log maps
# =============================================================================
#
# A rotation vector r = θ·u packs a turn into 3 numbers: its DIRECTION is the
# axis u, its LENGTH is the angle θ in radians. UR robots use it for the TCP
# orientation (x, y, z, rx, ry, rz in m and rad). It is also the natural
# "error" between two orientations (Kalman filters, hand-eye, optimization):
# 3 free numbers, no unit-norm constraint to maintain.
#
#   exp: r -> q = (cos(θ/2), sin(θ/2)·u) = (cos(θ/2), sin(θ/2)/θ · r)
#   log: q -> r = θ·u with θ = 2·atan2(|v|, w), u = v/|v|

# Below this angle (rad) we switch from the exact formula to a Taylor series,
# because the exact one divides by θ (or by |v| = sin(θ/2)), which -> 0.
# At 1e-6 the first neglected Taylor term is ~θ² ≈ 1e-12 relative: invisible.
_SMALL_ANGLE = 1e-6


def _as_vec3(r, what: str) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    if r.shape != (3,):
        raise ValueError(f"{what} must have shape (3,), got {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError(f"{what} contains NaN or inf: {r}")
    return r


def rotvec_to_quat(r) -> np.ndarray:
    """Rotation vector (rad) -> unit quaternion (w, x, y, z). The "exp map".

    Any length is accepted: θ > π just wraps (3π/2 about z is -π/2 about z).
    """
    r = _as_vec3(r, "rotation vector")
    theta = np.linalg.norm(r)
    if theta < _SMALL_ANGLE:
        # sin(θ/2)/θ = 1/2 - θ²/48 + ...  No division by θ, so θ = 0 is fine
        # (it gives the identity, as it should).
        k = 0.5 - theta * theta / 48.0
    else:
        k = np.sin(theta / 2.0) / theta
    return np.concatenate(([np.cos(theta / 2.0)], k * r))


def quat_to_rotvec(q) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> rotation vector (rad). The "log map".

    Always returns the SHORTEST turn: angle θ in [0, π].
    """
    q = quat_normalize(q)
    # q and -q are the same rotation but give θ and 2π - θ. Choosing w >= 0
    # picks the short way round (θ <= π), the one a robot should take.
    if q[0] < 0.0:
        q = -q
    w, v = q[0], q[1:]
    s = np.linalg.norm(v)  # = sin(θ/2) >= 0

    if s < _SMALL_ANGLE:
        # θ/s -> 2/w as s -> 0 (relative error ~s²/3). Avoids 0/0 at identity.
        return (2.0 / w) * v

    # atan2, not acos(w): acos is flat near w = 1 (small angles), so a rounding
    # error of 1e-16 in w becomes an angle error of ~1e-8 rad. atan2 uses both
    # w and s and stays accurate over the whole range, including θ ≈ π.
    theta = 2.0 * np.arctan2(s, w)
    return (theta / s) * v


def rotvec_to_matrix(r) -> np.ndarray:
    """Rotation vector (rad) -> 3x3 rotation matrix (via the quaternion)."""
    return quat_to_matrix(rotvec_to_quat(r))


def matrix_to_rotvec(R) -> np.ndarray:
    """3x3 rotation matrix -> rotation vector (rad), θ in [0, π].

    Going through the quaternion (Shepperd + atan2) avoids the textbook matrix
    log, which recovers the axis from (R - R.T) / (2 sin θ): that divides by
    sin θ ≈ 0 near 180°, the same trap as the naive matrix -> quat formula.
    """
    return quat_to_rotvec(matrix_to_quat(R))


# =============================================================================
# Sub-step 1d: distances and interpolation
# =============================================================================
#
# The angle between two orientations is the angle of the RELATIVE rotation
# q_rel = conj(q1) ⊗ q2 ("how do I turn from 1 to 2"). It is the only
# orientation distance that does not depend on the frame you express it in,
# unlike e.g. a difference of Euler angles (meaningless near gimbal lock and
# across the ±180° wrap).


def quat_angle(q1, q2) -> float:
    """Rotation angle (rad, in [0, π]) between two orientations. q and -q give 0."""
    q_rel = quat_multiply(quat_conjugate(quat_normalize(q1)), quat_normalize(q2))
    # |w| handles the double cover (q2 vs -q2) and gives the SHORT angle.
    # atan2 instead of 2·acos(|w|): acos is flat at w = 1, so a 1e-16 rounding
    # in w would read as ~1e-8 rad of error between identical orientations.
    return float(2.0 * np.arctan2(np.linalg.norm(q_rel[1:]), abs(q_rel[0])))


def rotation_angle(R1, R2) -> float:
    """Rotation angle (rad, in [0, π]) between two rotation matrices."""
    return quat_angle(matrix_to_quat(R1), matrix_to_quat(R2))


def pose_error(T_meas: Pose, T_ref: Pose) -> tuple[float, float]:
    """(translation error in m, rotation error in rad) between two poses.

    Both must be the SAME pair of frames (e.g. two estimates of T_base_part):
    comparing a T_base_part with a T_camera_part is a frame bug, so it raises.
    """
    if (T_meas.parent, T_meas.child) != (T_ref.parent, T_ref.child):
        raise ValueError(
            f"cannot compare T_{T_meas.parent}_{T_meas.child} with T_{T_ref.parent}_{T_ref.child}"
        )
    return float(np.linalg.norm(T_meas.t - T_ref.t)), rotation_angle(T_meas.R, T_ref.R)


def mean_pose(poses) -> Pose:
    """Average of several estimates of the SAME T_a_b (e.g. repeated camera shots).

    Translation: arithmetic mean. Rotation: the arithmetic mean of the matrices
    projected back onto SO(3) (SVD, det = +1). Fine for small scatter (a few
    degrees); not meant for orientations far apart.
    """
    poses = list(poses)
    if not poses:
        raise ValueError("mean_pose needs at least one pose")
    frames = {(T.parent, T.child) for T in poses}
    if len(frames) != 1:
        raise ValueError(f"cannot average poses of different frames: {sorted(frames)}")
    U, _, Vt = np.linalg.svd(np.mean([T.R for T in poses], axis=0))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return Pose(R, np.mean([T.t for T in poses], axis=0), poses[0].parent, poses[0].child)


def quat_slerp(q0, q1, s: float) -> np.ndarray:
    """Spherical linear interpolation, s in [0, 1], along the SHORTEST path.

        q(s) = q0 ⊗ exp(s · log(conj(q0) ⊗ q1))

    Constant angular speed. quat_to_rotvec already returns the short turn
    (θ <= π), so q1 and -q1 give the same path: no "the long way round"
    360° - θ swing of the wrist. Small angles are handled by the Taylor
    branches of the exp/log maps, so no separate lerp fallback is needed.

    Exception: at EXACTLY 180° (w_rel = 0) both directions are equally short,
    and q1 / -q1 pick opposite ones (+90° vs -90° at the midpoint). A caller
    that may command a half turn must choose the direction explicitly.
    """
    if not 0.0 <= s <= 1.0:
        raise ValueError(f"interpolation parameter s must be in [0, 1], got {s}")
    q0 = quat_normalize(q0)
    r = quat_to_rotvec(quat_multiply(quat_conjugate(q0), quat_normalize(q1)))
    return quat_normalize(quat_multiply(q0, rotvec_to_quat(s * r)))


def pose_interpolate(T0: Pose, T1: Pose, s: float) -> Pose:
    """Pose at fraction s from T0 to T1: straight line for t, SLERP for R."""
    if (T0.parent, T0.child) != (T1.parent, T1.child):
        raise ValueError(f"cannot interpolate T_{T0.parent}_{T0.child} to T_{T1.parent}_{T1.child}")
    q = quat_slerp(matrix_to_quat(T0.R), matrix_to_quat(T1.R), s)
    return Pose(quat_to_matrix(q), (1.0 - s) * T0.t + s * T1.t, T0.parent, T0.child)
