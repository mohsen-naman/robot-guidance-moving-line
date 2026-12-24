"""Static guidance: follow a part that lands somewhere new each cycle.

Teach once (the part at its reference placement):
    T_base_partref           where the part was when the path was taught
    T_part_tool_k            each waypoint, stored IN THE PART FRAME
Each cycle:
    T_base_part   = T_base_flange @ T_flange_camera(calibrated) @ T_camera_part
    T_base_tool_k = T_base_part @ T_part_tool_k                    (part-frame form)
                  = D_base @ T_base_tool_k_taught                  (offset form)
      with the offset  D_base = T_base_part @ T_base_partref^-1    (a base->base motion,
      applied on the LEFT, i.e. expressed in the base/user frame). Both forms are
      the same matrix product; see steps/04_static_guidance/LEARN.md.
Before sending: IK for every waypoint (chained), joint limits, singularity margin,
joint jump. All or nothing: a rejected path returns no joints at all.

Frames: "base" (robot base = user frame here), "flange", "camera", "part", "tool"
(the TCP at a waypoint). T_base_partref and T_base_part are both poses of the
frame "part": the same rigid frame at two placements. Units: m, rad.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from core.transforms import Pose, pose_error
from core.ur5e import DH, SINGULARITY_THRESHOLDS, UnreachableError, ik_closest, near_singularities

T_FLANGE_TOOL_NONE = Pose(np.eye(3), np.zeros(3), "flange", "tool")
# Default max joint change between consecutive WAYPOINTS. A larger jump means IK
# switched branch (elbow / wrist flip) or the waypoints are far apart: either
# way the robot would swing through space we did not check. The move from
# q_current to the first waypoint is a transfer move (planned in steps 5-6), so
# it only seeds the IK branch; it is limited only if max_transfer_step is given.
# Known simplification: a fixed angle, not scaled by waypoint spacing (for seam
# points 4 cm apart, 60 deg of wrist motion is already a near-singular spin).
MAX_JOINT_STEP_DEFAULT = np.radians(60.0)
# Plausibility clamp: how far (part-origin shift m, rotation rad) the part may be
# from the reference. Set from the line's presentation tolerance; beyond it the
# detection (or the part) is suspect, even if the robot could reach it.
MAX_OFFSET_DEFAULT = (0.08, np.radians(20.0))


def _check(T: Pose, parent: str, child: str, what: str) -> None:
    if (T.parent, T.child) != (parent, child):
        raise ValueError(f"{what}: expected T_{parent}_{child}, got T_{T.parent}_{T.child}")


@dataclass(frozen=True)
class TaughtPath:
    """The path as taught: reference part pose + waypoints in the part frame."""
    T_base_partref: Pose
    T_part_tool: tuple  # tuple[Pose, ...], each T_part_tool
    names: tuple = ()

    def __post_init__(self):
        _check(self.T_base_partref, "base", "part", "reference part pose")
        if len(self.T_part_tool) == 0:
            raise ValueError("a taught path needs at least one waypoint")
        for k, T in enumerate(self.T_part_tool):
            _check(T, "part", "tool", f"waypoint {k}")


def teach_path(T_base_partref: Pose, T_base_tool_taught, names=()) -> TaughtPath:
    """Store jogged waypoints (base frame) in the part frame: T_part_tool = T_part_base @ T_base_tool."""
    T_part_base = T_base_partref.inv()
    return TaughtPath(T_base_partref, tuple(T_part_base @ T for T in T_base_tool_taught), tuple(names))


def measure_part_pose(T_base_flange: Pose, T_flange_camera: Pose, T_camera_part: Pose) -> Pose:
    """T_base_part from the robot pose AT CAPTURE, the calibrated camera mount and the vision result."""
    _check(T_base_flange, "base", "flange", "robot pose")
    _check(T_flange_camera, "flange", "camera", "hand-eye calibration")
    _check(T_camera_part, "camera", "part", "vision result")
    return T_base_flange @ T_flange_camera @ T_camera_part


def correct_waypoints(T_base_part: Pose, taught: TaughtPath) -> list[Pose]:
    """Part-frame form: T_base_tool_k = T_base_part @ T_part_tool_k."""
    _check(T_base_part, "base", "part", "measured part pose")
    return [T_base_part @ T for T in taught.T_part_tool]


def offset_in_base(T_base_part: Pose, T_base_partref: Pose) -> Pose:
    """The correction as a motion of the base (user) frame: D = T_base_part @ T_base_partref^-1.

    Returns T_base_base: apply it on the LEFT of base-frame targets,
    D @ T_base_tool_taught. Applying it on the right (in the tool frame) is the
    classic wrong-frame bug; Pose's frame check refuses it.
    """
    _check(T_base_part, "base", "part", "measured part pose")
    _check(T_base_partref, "base", "part", "reference part pose")
    return T_base_part @ T_base_partref.inv()


class GuidanceResult(NamedTuple):
    accepted: bool
    q_path: np.ndarray | None  # (n_waypoints, 6) rad, or None when rejected
    reason: str
    # max |q_path[0] - q_current| (rad): size of the transfer move to the first
    # waypoint, which the path checks do not cover. None if no waypoint was solved.
    transfer_step: float | None = None


def correct_path(T_base_part_measured: Pose, taught: TaughtPath, q_current, *, dh: DH,
                 joint_limits, T_flange_tool: Pose,
                 max_joint_step: float = MAX_JOINT_STEP_DEFAULT,
                 max_transfer_step: float | None = None,
                 max_offset: tuple[float, float] | None = MAX_OFFSET_DEFAULT,
                 singularity_thresholds=SINGULARITY_THRESHOLDS) -> GuidanceResult:
    """Corrected joint path for the measured part, or a reject with the reason.

    dh, joint_limits and T_flange_tool are required on purpose: the sim
    (MENAGERIE_*) and the real robot (calibrated table, controller limits)
    differ, and a silent default is a silent millimetre (or, for a forgotten
    TCP, decimetre) error. Use T_FLANGE_TOOL_NONE to target the flange itself.

    Checks, in order (the first failure is the reason):
    1. plausibility: the part moved at most max_offset = (m, rad) from the
       reference (part-origin shift, rotation angle); None disables. A larger
       offset is a wrong detection or a wrong part, which no kinematic check sees.
    2. q_current inside the limits.
    3. per waypoint: IK (chained: waypoint k closest to waypoint k-1, the first
       to q_current, so the path stays on one branch), joint limits,
       singularity margins, joint jump vs the previous waypoint (k > 0).
       The transfer q_current -> waypoint 0 is only limited if max_transfer_step
       is given; its size is always returned in transfer_step.
    Known limits: only the IK branch closest to the seed is tried, so a pose
    whose closest branch violates a limit is rejected even if another branch
    would pass (conservative); motion BETWEEN waypoints is not checked.
    """
    _check(T_flange_tool, "flange", "tool", "TCP")
    q_prev = np.asarray(q_current, dtype=float)
    lim = np.asarray(joint_limits, dtype=float)
    if q_prev.shape != (6,) or lim.shape != (6, 2):
        raise ValueError("q_current must be (6,) and joint_limits (6, 2)")
    if max_offset is not None:
        _check(T_base_part_measured, "base", "part", "measured part pose")
        d_t, d_r = pose_error(T_base_part_measured, taught.T_base_partref)
        if d_t > max_offset[0] or d_r > max_offset[1]:
            return GuidanceResult(False, None, f"implausible offset: part moved {d_t * 1e3:.0f} mm / "
                                               f"{np.degrees(d_r):.1f} deg from the reference (max "
                                               f"{max_offset[0] * 1e3:.0f} mm / {np.degrees(max_offset[1]):.0f} deg)")
    if np.any(q_prev < lim[:, 0]) or np.any(q_prev > lim[:, 1]):
        return GuidanceResult(False, None, f"current joints outside limits: {np.round(q_prev, 3).tolist()}")
    names = taught.names or tuple(f"wp{k}" for k in range(len(taught.T_part_tool)))
    q_path, transfer = [], None
    for k, T_base_tool in enumerate(correct_waypoints(T_base_part_measured, taught)):
        _check(T_base_tool, "base", "tool", f"waypoint {k}")
        where = f"waypoint {k} ({names[k]})"
        try:
            q = ik_closest(T_base_tool, q_prev, dh, T_flange_tool=T_flange_tool)
        except UnreachableError as e:
            return GuidanceResult(False, None, f"{where}: unreachable ({e})", transfer)
        step = float(np.max(np.abs(q - q_prev)))
        if k == 0:
            transfer = step
        out = np.flatnonzero((q < lim[:, 0]) | (q > lim[:, 1]))
        if out.size:
            return GuidanceResult(False, None, f"{where}: joint limit on joint(s) {(out + 1).tolist()}", transfer)
        sing = near_singularities(q, dh, singularity_thresholds)
        if sing:
            return GuidanceResult(False, None, f"{where}: too close to {'/'.join(sing)} singularity", transfer)
        limit = max_joint_step if k > 0 else max_transfer_step
        if limit is not None and step > limit:
            j = int(np.argmax(np.abs(q - q_prev))) + 1
            what = "jumps" if k > 0 else "transfer move from q_current is"
            return GuidanceResult(False, None, f"{where}: joint {j} {what} {np.degrees(step):.0f} deg "
                                               f"(> {np.degrees(limit):.0f}): branch flip or too far", transfer)
        q_path.append(q)
        q_prev = q
    return GuidanceResult(True, np.array(q_path), "ok", transfer)
