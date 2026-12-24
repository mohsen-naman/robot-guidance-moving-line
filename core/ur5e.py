"""UR5e kinematics: DH model, forward kinematics, analytical IK, Jacobian, singularities.

Frames (all poses are core.transforms.Pose with named frames):
- "base"   : the UR base frame of the DH model (z up along joint 1, x/y as in the
             UR controller's "Base" feature; this is the frame of get_actual_tcp_pose
             with an empty TCP).
- "flange" : the tool flange (tool0) at the end of joint 6, z out of the flange.
- "tool"   : any TCP mounted on the flange, via a fixed T_flange_tool.

Units: SI (m, rad). Joint order: base(shoulder pan), shoulder(lift), elbow,
wrist 1, wrist 2, wrist 3, matching the UR controller and the MuJoCo model.

Sub-step 2a: DH table + FK. 2b: IK. 2c: Jacobian + singularities.
"""

from dataclasses import dataclass

import numpy as np

from core.transforms import Pose


# =============================================================================
# Sub-step 2a: DH parameters and forward kinematics
# =============================================================================

@dataclass(frozen=True)
class DH:
    """Standard (Denavit-Hartenberg) parameters, one entry per joint.

    Link transform i-1 -> i:  T = Rz(θ_i) · Tz(d_i) · Tx(a_i) · Rx(α_i)
    UR publishes its robots in this standard (not modified/Craig) convention.
    """
    d: tuple
    a: tuple
    alpha: tuple


# Official UR5e nominal values (Universal Robots, "DH parameters for calculations
# of kinematics and dynamics"). A real robot ships with its own calibrated
# offsets (calibration.conf); these nominal ones are within ~1 mm of it.
UR5E_DH = DH(
    d=(0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996),
    a=(0.0, -0.425, -0.3922, 0.0, 0.0, 0.0),
    alpha=(np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0),
)

# UR5e joint range: every joint is ±360° (the MuJoCo model limits the elbow to ±180°
# for self-collision; we keep the controller range here).
JOINT_LIMITS = np.full((6, 2), [-2 * np.pi, 2 * np.pi])


def _as_q(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if q.shape != (6,):
        raise ValueError(f"joint vector must have shape (6,), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError(f"joint vector contains NaN or inf: {q}")
    return q


def _link(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """4x4 standard-DH link transform Rz(θ) Tz(d) Tx(a) Rx(α)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def fk_frames(q, dh: DH = UR5E_DH) -> list[np.ndarray]:
    """[T_0_0, T_0_1, ..., T_0_6] as 4x4 arrays (frame 0 = base, 6 = flange).

    Raw matrices on purpose: this is the inner loop of the Jacobian. Use fk()
    for a named Pose.
    """
    q = _as_q(q)
    T = np.eye(4)
    frames = [T]
    for i in range(6):
        T = T @ _link(q[i], dh.d[i], dh.a[i], dh.alpha[i])
        frames.append(T)
    return frames


def fk(q, dh: DH = UR5E_DH, T_flange_tool: Pose | None = None) -> Pose:
    """T_base_flange for joints q (rad), or T_base_tool if a TCP pose is given."""
    T_base_flange = Pose.from_matrix(fk_frames(q, dh)[-1], "base", "flange")
    if T_flange_tool is None:
        return T_base_flange
    return T_base_flange @ T_flange_tool  # frame check: tool must hang on "flange"


# =============================================================================
# Sub-step 2b: analytical inverse kinematics (8 solutions)
# =============================================================================
#
# The UR geometry (joints 2, 3, 4 parallel; joints 5 and 6 axes cross) gives a
# closed form with 3 binary choices = up to 8 solutions:
#   θ1: shoulder left / right   (2)  from the wrist-centre position p05
#   θ5: wrist up / down         (2)  from the flange position seen from θ1
#   θ3: elbow up / down         (2)  planar 2-link problem in the arm plane
# θ6, θ2, θ4 then follow uniquely. Reference: K. Hawkins, "Analytic Inverse
# Kinematics for the Universal Robots UR-5/UR-10 Arms" (2013).

# |cos| may exceed 1 by rounding when the target is exactly on a boundary
# (fully stretched arm, wrist-centre exactly on the shoulder cylinder). Inside
# this band we clip; beyond it the target is genuinely out of reach.
_ACOS_TOL = 1e-9
# Below this |sin θ5| joints 4 and 6 are (numerically) parallel: θ6 is not
# determined by the pose, only θ4 + θ6 is (wrist singularity).
_WRIST_SING_TOL = 1e-6


class UnreachableError(ValueError):
    """No IK solution: the reason lists why each branch failed."""


def wrap_angle(x):
    """Wrap angle(s) to [-π, π)."""
    return (np.asarray(x, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def _safe_acos(c: float, what: str, notes: list[str]) -> float | None:
    if abs(c) > 1.0 + _ACOS_TOL:
        notes.append(f"{what}: cos = {c:.6f} outside [-1, 1]")
        return None
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def ik_all(T_base_flange: Pose, dh: DH = UR5E_DH, q6_free: float = 0.0):
    """All analytical IK solutions for a flange pose.

    Returns (Q, notes): Q is (N, 6) with N <= 8 distinct solutions, angles
    wrapped to [-π, π); notes explain every missing branch (out of reach,
    singular wrist, coincident branches). N = 0 means unreachable.

    q6_free: value given to θ6 when the wrist is singular (sin θ5 ≈ 0). There
    the pose fixes only θ4 + θ6, so any θ6 works; pass the current θ6 to keep
    wrist 3 still.
    """
    if (T_base_flange.parent, T_base_flange.child) != ("base", "flange"):
        raise ValueError(
            f"IK needs T_base_flange, got T_{T_base_flange.parent}_{T_base_flange.child} "
            "(for a TCP, use ik_closest(..., T_flange_tool=...))"
        )
    d1, _, _, d4, d5, d6 = dh.d
    a2, a3 = dh.a[1], dh.a[2]
    T06 = T_base_flange.as_matrix()
    notes: list[str] = []
    sols = []

    # θ1: wrist centre p05 (origin of frame 5) is d6 behind the flange along z6.
    p05 = T06 @ np.array([0.0, 0.0, -d6, 1.0])
    r = np.hypot(p05[0], p05[1])
    if r < 1e-12:
        notes.append("wrist centre on the joint-1 axis: θ1 undefined (shoulder singularity)")
        return np.zeros((0, 6)), notes
    # The arm plane is offset by d4 from joint 1: the wrist centre must lie
    # outside a cylinder of radius d4 around the base z axis.
    psi = np.arctan2(p05[1], p05[0])
    phi = _safe_acos(d4 / r, "θ1 (wrist centre inside the d4 shoulder cylinder)", notes)
    if phi is None:
        return np.zeros((0, 6)), notes

    for s1 in (+1, -1):
        th1 = psi + s1 * phi + np.pi / 2
        c1, sn1 = np.cos(th1), np.sin(th1)
        # θ5: flange position projected on the joint-2 axis direction (s1, -c1, 0).
        th5_abs = _safe_acos((T06[0, 3] * sn1 - T06[1, 3] * c1 - d4) / d6,
                             f"θ5 (θ1={th1:+.3f})", notes)
        if th5_abs is None:
            continue
        wrist_singular = abs(np.sin(th5_abs)) < _WRIST_SING_TOL
        if wrist_singular:
            # Snap θ5 to exactly 0 or π: ±θ5 is then ONE solution, not two that
            # differ by rounding, and θ4 is computed for an exactly singular wrist.
            th5_abs = 0.0 if th5_abs < np.pi / 2 else np.pi
            msg = "wrist singularity (sin θ5 ≈ 0): θ6 set to q6_free, only θ4 ± θ6 is defined"
            if msg not in notes:
                notes.append(msg)
        for s5 in ((+1,) if wrist_singular else (+1, -1)):
            th5 = s5 * th5_abs
            sin5 = np.sin(th5)
            # θ6: the joint-2 axis z1 = (s1, -c1, 0), seen in flange coordinates,
            # is v = (s5·c6, -s5·s6, c5). Divide by s5 to read θ6 (keeps its sign).
            if wrist_singular:
                th6 = q6_free
            else:
                v = T06[:3, :3].T @ np.array([sn1, -c1, 0.0])
                th6 = np.arctan2(-v[1] / sin5, v[0] / sin5)

            # Strip joints 1, 5, 6 off: T14 = T01^-1 T06 T56^-1 T45^-1.
            T01 = _link(th1, d1, 0.0, dh.alpha[0])
            T45 = _link(th5, d5, 0.0, dh.alpha[4])
            T56 = _link(th6, d6, 0.0, dh.alpha[5])
            T14 = np.linalg.inv(T01) @ T06 @ np.linalg.inv(T45 @ T56)
            # Origin of frame 3 in frame 1 (frame 4 origin minus d4 along its y).
            p13 = T14 @ np.array([0.0, -d4, 0.0, 1.0])
            px, py = p13[0], p13[1]
            c3 = (px * px + py * py - a2 * a2 - a3 * a3) / (2 * a2 * a3)
            th3_abs = _safe_acos(c3, f"θ3 (θ1={th1:+.3f}, θ5={th5:+.3f}: arm too stretched or folded)", notes)
            if th3_abs is None:
                continue
            for s3 in (+1, -1):
                th3 = s3 * th3_abs
                # Planar 2-link: p = a2·(c2, s2) + a3·(c23, s23).
                th2 = np.arctan2(py, px) - np.arctan2(a3 * np.sin(th3), a2 + a3 * np.cos(th3))
                # R14 = Rz(θ2+θ3+θ4)·Rx(π/2): its x column is (cos θ234, sin θ234, 0).
                th234 = np.arctan2(T14[1, 0], T14[0, 0])
                th4 = th234 - th2 - th3
                sols.append(wrap_angle([th1, th2, th3, th4, th5, th6]))

    # Boundaries (θ5 = 0, θ3 = 0, r = d4) make ± branches coincide: keep one copy.
    unique: list[np.ndarray] = []
    for q in sols:
        if not any(np.max(np.abs(wrap_angle(q - u))) < 1e-9 for u in unique):
            unique.append(q)
    if len(unique) < len(sols):
        notes.append(f"{len(sols) - len(unique)} duplicate solution(s) removed (branches coincide on a boundary)")
    Q = np.array(unique).reshape(-1, 6)
    return Q, notes


def _unwrap_towards(q, q_ref) -> np.ndarray:
    """Shift each joint by a multiple of 2π to be closest to q_ref, inside the limits.

    UR joints turn ±360°, so θ and θ ± 2π are different robot states. Without
    this, a target at +179° from a current +181° (= -179° wrapped) would be
    reached by unwinding 358° instead of moving 2°.
    """
    q = q_ref + wrap_angle(q - q_ref)
    lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
    q = np.where(q > hi, q - 2 * np.pi, q)
    q = np.where(q < lo, q + 2 * np.pi, q)
    return q


def ik_closest(T_base_target: Pose, q_current, dh: DH = UR5E_DH,
               T_flange_tool: Pose | None = None) -> np.ndarray:
    """The IK solution closest to q_current (max joint move, i.e. the slowest joint).

    T_base_target is T_base_flange, or T_base_tool when T_flange_tool is given.
    Raises UnreachableError (with the per-branch reasons) if there is none.
    """
    q_current = _as_q(q_current)
    if T_flange_tool is not None:
        T_base_target = T_base_target @ T_flange_tool.inv()  # T_base_tool @ T_tool_flange
    Q, notes = ik_all(T_base_target, dh, q6_free=q_current[5])
    if len(Q) == 0:
        raise UnreachableError("no IK solution: " + "; ".join(notes))
    Q = np.array([_unwrap_towards(q, q_current) for q in Q])
    # Infinity norm: with all joints moving in sync, travel time is set by the
    # joint that moves most. Ties are broken by the Euclidean norm.
    cost = np.max(np.abs(Q - q_current), axis=1) + 1e-6 * np.linalg.norm(Q - q_current, axis=1)
    return Q[int(np.argmin(cost))]


# =============================================================================
# Sub-step 2c: geometric Jacobian and singularities
# =============================================================================

def jacobian(q, dh: DH = UR5E_DH) -> np.ndarray:
    """6x6 geometric Jacobian of the FLANGE, expressed in the BASE frame.

        [v; ω] = J(q) · q̇
    v: linear velocity of the flange origin, ω: angular velocity of the flange,
    both in base-frame coordinates. Column i (revolute joint i, axis z_{i-1}
    through point p_{i-1}):  [z_{i-1} × (p_flange − p_{i-1});  z_{i-1}].
    """
    frames = fk_frames(q, dh)
    p_e = frames[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z, p = frames[i][:3, 2], frames[i][:3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


def singularity_margins(q, dh: DH = UR5E_DH) -> dict[str, float]:
    """Distance to each UR singularity. All three are 0 exactly at the singularity.

    For the UR geometry  det J = a2 · a3 · sin θ3 · sin θ5 · ρ  with
        ρ = a2·cos θ2 + a3·cos(θ2+θ3) + d5·sin(θ2+θ3+θ4)    [m]
    - elbow    : |sin θ3|  arm fully stretched or folded back (reach boundary)
    - wrist    : |sin θ5|  joint 4 and joint 6 axes parallel (θ4, θ6 trade off)
    - shoulder : |ρ| [m]   ρ is the horizontal distance of the wrist point (frame-5
                           origin) from the vertical plane that contains the joint-1
                           axis and is parallel to the joint-2 axis (= x of the wrist
                           point in frame 1). Joint 1 moves the wrist point with
                           v = d4·x1 − ρ·z1: only ρ gives a sideways motion along the
                           joint-2 axis z1, which no other joint provides. At ρ = 0
                           that Cartesian direction is lost.
                           It is the UR version of "wrist centre above the base".
    """
    q = _as_q(q)
    a2, a3, d5 = dh.a[1], dh.a[2], dh.d[4]
    rho = a2 * np.cos(q[1]) + a3 * np.cos(q[1] + q[2]) + d5 * np.sin(q[1] + q[2] + q[3])
    return {"shoulder": float(abs(rho)), "elbow": float(abs(np.sin(q[2]))),
            "wrist": float(abs(np.sin(q[4])))}


# Defaults for "too close to a singularity": below these, joint speeds for a
# modest Cartesian speed blow up (≈ 1 / margin). shoulder in m, others |sin|.
SINGULARITY_THRESHOLDS = {"shoulder": 0.05, "elbow": np.sin(np.radians(5)),
                          "wrist": np.sin(np.radians(5))}


def near_singularities(q, dh: DH = UR5E_DH, thresholds=SINGULARITY_THRESHOLDS) -> list[str]:
    """Names of the singularities q is closer to than the thresholds ([] = safe)."""
    m = singularity_margins(q, dh)
    return [k for k in ("shoulder", "elbow", "wrist") if m[k] < thresholds[k]]
